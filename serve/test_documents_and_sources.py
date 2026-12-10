# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for OOXML/PDF document ingestion, image/document source security policy,
and Linux PR_SET_PDEATHSIG lifeline child process lifetime guarantees.
"""
from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import documents, image_source, lifeline, server  # noqa: E402


def _zip_bytes(entries: dict[str, str | bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, body in entries.items():
            z.writestr(name, body)
    return buf.getvalue()


class DocumentIngestion(unittest.TestCase):
    def test_ooxml_docx_pptx_xlsx_and_zip_bomb_limits(self):
        docx = _zip_bytes({
            "word/document.xml": (
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                '<w:body><w:p><w:r><w:t>Hello Word</w:t></w:r></w:p>'
                '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>A1</w:t></w:r></w:p></w:tc>'
                '<w:tc><w:p><w:r><w:t>B1</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>'
            ),
        })
        items = server.read_file(docx, None, "doc.docx", vision=False)
        self.assertIn("Hello Word", items[0]["text"])
        self.assertIn("A1 | B1", items[0]["text"])

        pptx = _zip_bytes({
            "ppt/presentation.xml": (
                '<p:presentation xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<p:sldIdLst><p:sldId r:id="r1"/></p:sldIdLst></p:presentation>'
            ),
            "ppt/_rels/presentation.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="r1" Target="slides/slide1.xml"/></Relationships>'
            ),
            "ppt/slides/slide1.xml": (
                '<p:sld xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
                'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                '<a:p><a:r><a:t>Slide One</a:t></a:r></a:p></p:sld>'
            ),
        })
        items = server.read_file(pptx, None, "deck.pptx", vision=False)
        self.assertIn("1 slides", items[0]["text"])
        self.assertIn("[slide 1]\nSlide One", items[0]["text"])

        xlsx = _zip_bytes({
            "xl/workbook.xml": (
                '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
                '<sheets><sheet name="Sales" r:id="r1"/></sheets></workbook>'
            ),
            "xl/_rels/workbook.xml.rels": (
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                '<Relationship Id="r1" Target="worksheets/sheet1.xml"/></Relationships>'
            ),
            "xl/sharedStrings.xml": (
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                '<si><t>Widget</t></si></sst>'
            ),
            "xl/worksheets/sheet1.xml": (
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
                '<row><c t="s"><v>0</v></c><c><v>42</v></c><c t="b"><v>1</v></c></row>'
                '</sheetData></worksheet>'
            ),
        })
        items = server.read_file(xlsx, None, "sheet.xlsx", vision=False)
        self.assertIn("1 sheets", items[0]["text"])
        self.assertIn("Widget | 42 | TRUE", items[0]["text"])

        with mock.patch.object(documents, "MAX_OFFICE_ENTRIES", 2):
            with self.assertRaisesRegex(ValueError, "too many entries"):
                server.read_file(xlsx, None, "bomb.xlsx", vision=False)
        with mock.patch.object(documents, "MAX_PART_BYTES", 32):
            with self.assertRaisesRegex(ValueError, "larger than"):
                server.read_file(docx, None, "big.docx", vision=False)
        with self.assertRaisesRegex(ValueError, "PDF"):
            server.read_file(docx, None, "doc.docx", vision=False, pages="1")

    def test_pdf_pages_selection_and_sparse_embedded_image_extraction(self):
        try:
            import pypdf
            from PIL import Image
        except ImportError:
            self.skipTest("pypdf or Pillow not installed")

        img_pdf = io.BytesIO()
        Image.new("RGB", (128, 128), (12, 34, 56)).save(img_pdf, format="PDF")
        writer = pypdf.PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.add_blank_page(width=200, height=200)
        writer.add_page(pypdf.PdfReader(io.BytesIO(img_pdf.getvalue())).pages[0])
        buf = io.BytesIO()
        writer.write(buf)
        pdf_bytes = buf.getvalue()

        items = server.read_file(pdf_bytes, "application/pdf", "scan.pdf", vision=True, pages="1,3")
        self.assertIn("3 pages, read 1,3", items[0]["text"])
        images = [it for it in items if it["type"] == "image"]
        self.assertEqual(len(images), 1)

        with self.assertRaisesRegex(ValueError, "past its end"):
            server.read_file(pdf_bytes, "application/pdf", "scan.pdf", vision=False, pages="1-4")


class ImageSourcePolicy(unittest.TestCase):
    def test_remote_reason_and_windows_path_and_ip_checks(self):
        self.assertEqual(image_source.remote_reason(("127.0.0.1", 1), {"Host": "127.0.0.1:8095"}), "")
        self.assertEqual(
            image_source.remote_reason(("127.0.0.1", 1), {"Host": "localhost:8095", "Sec-Fetch-Site": "none"}), "",
        )
        self.assertEqual(image_source.remote_reason(("10.0.0.5", 1), {"Host": "127.0.0.1:8095"}), "peer")
        self.assertEqual(
            image_source.remote_reason(("127.0.0.1", 1), {"Host": "127.0.0.1:8095", "X-Forwarded-For": "1.2.3.4"}),
            "forwarded",
        )
        self.assertEqual(
            image_source.remote_reason(("127.0.0.1", 1), {"Host": "127.0.0.1:8095", "Origin": "http://127.0.0.1:8095"}),
            "origin",
        )
        self.assertEqual(
            image_source.remote_reason(("127.0.0.1", 1), {"Host": "127.0.0.1:8095", "Sec-Fetch-Site": "same-origin"}),
            "origin",
        )
        self.assertEqual(image_source.remote_reason(("127.0.0.1", 1), {"Host": "example.com"}), "host")

        for bad_nt in (r"C:\a\CON.png", r"C:\a\COM1", r"C:\a\x.png:ads", r"\\host\share\x.png", r"C:\a\bad."):
            self.assertTrue(image_source.windows_path_refused(bad_nt), bad_nt)
        self.assertFalse(image_source.windows_path_refused(r"C:\a\good.png"))

        self.assertFalse(image_source.is_public_address("127.0.0.1"))
        self.assertFalse(image_source.is_public_address("169.254.169.254"))
        self.assertTrue(image_source.is_public_address("8.8.8.8"))

    def test_image_dir_remote_only_and_fifo_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "allowed"
            root.mkdir()
            ok_file = root / "ok.bin"
            ok_file.write_bytes(b"PAYLOAD")
            outside = Path(td) / "secret.bin"
            outside.write_bytes(b"SECRET")
            escape = root / "escape.bin"
            if hasattr(os, "symlink"):
                os.symlink(outside, escape)
            fifo = root / "pipe"
            if hasattr(os, "mkfifo"):
                os.mkfifo(fifo)

            base = image_source.image_sources_of(dirs=[str(root)], remote_only=True)
            req = image_source.policy_for_request(base, ("127.0.0.1", 1), {"Host": "127.0.0.1:8095"})
            self.assertFalse(req.local)
            self.assertEqual(image_source.load_image(str(ok_file), req), b"PAYLOAD")

            refused = [str(outside), "http://127.0.0.1:8095/x"]
            if escape.is_symlink():
                refused.append(str(escape))
            if fifo.exists():
                refused.append(str(fifo))
            for src in refused:
                with self.subTest(src=src), self.assertRaises(image_source.ImageRefused):
                    image_source.load_image(src, req)

            if fifo.exists():
                local_req = image_source.policy_for_request(
                    image_source.image_sources_of(), ("127.0.0.1", 1), {"Host": "127.0.0.1:8095"},
                )
                with self.assertRaises(image_source.ImageRefused):
                    image_source.load_image(str(fifo), local_req)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux PR_SET_PDEATHSIG test")
class LinuxLifeline(unittest.TestCase):
    def test_ephemeral_thread_spawn_survives_and_sigkill_parent_ends_child(self):
        holder: list[subprocess.Popen] = []

        def spawn_on_worker():
            holder.append(lifeline.popen(
                [sys.executable, "-c", 'import time; print("UP", flush=True); time.sleep(30)'],
                stdout=subprocess.PIPE, text=True,
            ))

        t = threading.Thread(target=spawn_on_worker)
        t.start()
        t.join(5.0)
        proc = holder[0]
        try:
            assert proc.stdout is not None
            self.assertEqual(proc.stdout.readline().strip(), "UP")
            time.sleep(0.1)
            self.assertIsNone(proc.poll())
            self.assertEqual(os.getpgid(proc.pid), proc.pid)
        finally:
            if proc.stdout is not None:
                proc.stdout.close()
            lifeline.reap(grace=2.0)

        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "child.pid"
            code = (
                "import sys, time\n"
                "from pathlib import Path\n"
                "from serve import lifeline\n"
                'p = lifeline.popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
                f"Path({str(pid_file)!r}).write_text(str(p.pid))\n"
                'print("READY", flush=True)\n'
                "time.sleep(60)\n"
            )
            parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
            try:
                assert parent.stdout is not None
                self.assertEqual(parent.stdout.readline().strip(), "READY")
                child_pid = int(pid_file.read_text().strip())
                os.kill(parent.pid, signal.SIGKILL)
                parent.wait(timeout=5)
            finally:
                if parent.stdout is not None:
                    parent.stdout.close()
            deadline = time.monotonic() + 3.0
            dead = False
            while time.monotonic() < deadline:
                try:
                    os.kill(child_pid, 0)
                    time.sleep(0.05)
                except ProcessLookupError:
                    dead = True
                    break
            self.assertTrue(dead, f"child {child_pid} survived parent SIGKILL")


if __name__ == "__main__":
    unittest.main()
