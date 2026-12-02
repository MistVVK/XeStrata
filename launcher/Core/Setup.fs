// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later

/// setup.py run by the bundled Python: with --json for the GUI (its lines as messages, its questions answered on
/// stdin), or on the console as it is for the CLI.
module Xestrata.Launcher.Setup

open System
open System.Diagnostics
open System.IO
open System.Runtime.InteropServices
open System.Text
open System.Threading
open System.Threading.Tasks

module private Native =
    [<Struct; StructLayout(LayoutKind.Sequential)>]
    type JOBOBJECT_BASIC_LIMIT_INFORMATION =
        val mutable PerProcessUserTimeLimit: int64
        val mutable PerJobUserTimeLimit: int64
        val mutable LimitFlags: uint32
        val mutable MinimumWorkingSetSize: unativeint
        val mutable MaximumWorkingSetSize: unativeint
        val mutable ActiveProcessLimit: uint32
        val mutable Affinity: unativeint
        val mutable PriorityClass: uint32
        val mutable SchedulingClass: uint32

    [<Struct; StructLayout(LayoutKind.Sequential)>]
    type IO_COUNTERS =
        val mutable ReadOperationCount: uint64
        val mutable WriteOperationCount: uint64
        val mutable OtherOperationCount: uint64
        val mutable ReadTransferCount: uint64
        val mutable WriteTransferCount: uint64
        val mutable OtherTransferCount: uint64

    [<Struct; StructLayout(LayoutKind.Sequential)>]
    type JOBOBJECT_EXTENDED_LIMIT_INFORMATION =
        val mutable BasicLimitInformation: JOBOBJECT_BASIC_LIMIT_INFORMATION
        val mutable IoInfo: IO_COUNTERS
        val mutable ProcessMemoryLimit: unativeint
        val mutable JobMemoryLimit: unativeint
        val mutable PeakProcessMemoryUsed: unativeint
        val mutable PeakJobMemoryUsed: unativeint

    [<Literal>]
    let JobObjectExtendedLimitInformation = 9

    [<Literal>]
    let JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000u

    [<Literal>]
    let SIGTERM = 15

    [<Literal>]
    let SIGKILL = 9

    [<DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)>]
    extern nativeint CreateJobObjectW(nativeint lpJobAttributes, string lpName)

    [<DllImport("kernel32.dll", SetLastError = true)>]
    extern bool SetInformationJobObject(
        nativeint hJob,
        int infoClass,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION& lpJobObjectInfo,
        uint32 cbJobObjectInfoLength
    )

    [<DllImport("kernel32.dll", SetLastError = true)>]
    extern bool AssignProcessToJobObject(nativeint hJob, nativeint hProcess)

    [<DllImport("kernel32.dll", SetLastError = true)>]
    extern bool TerminateJobObject(nativeint hJob, uint32 uExitCode)

    [<DllImport("kernel32.dll", SetLastError = true)>]
    extern bool CloseHandle(nativeint hObject)

    [<DllImport("libc", SetLastError = true)>]
    extern int kill(int pid, int sigNum)

/// Windows: binds `proc` and its whole tree (setup.py -> server.py -> engines) to a Job Object that tears the tree
/// down when closed (or terminated on fallback).  Returns 0n on Linux or if Windows refuses the job.
let private attachJob (proc: Process) : nativeint =
    if not Platform.isWindows then 0n else
    try
        let hJob = Native.CreateJobObjectW(0n, null)
        if hJob = 0n then 0n else
        let mutable info = Unchecked.defaultof<Native.JOBOBJECT_EXTENDED_LIMIT_INFORMATION>
        info.BasicLimitInformation.LimitFlags <- Native.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        let size = uint32 (Marshal.SizeOf<Native.JOBOBJECT_EXTENDED_LIMIT_INFORMATION>())
        if Native.SetInformationJobObject(hJob, Native.JobObjectExtendedLimitInformation, &info, size)
           && Native.AssignProcessToJobObject(hJob, proc.Handle) then
            hJob
        else
            Native.CloseHandle hJob |> ignore
            0n
    with _ ->
        0n

/// Linux: direct child PIDs of `pid` from /proc/<pid>/task/*/children (empty when gone or unreadable).
let private directChildren (pid: int) : int list =
    if Platform.isWindows then [] else
    try
        let taskDir = sprintf "/proc/%d/task" pid
        if not (Directory.Exists taskDir) then [] else
        Directory.GetDirectories taskDir
        |> Seq.collect (fun t ->
            let path = Path.Combine(t, "children")
            try
                if File.Exists path then
                    File.ReadAllText(path).Split([| ' '; '\t'; '\r'; '\n' |], StringSplitOptions.RemoveEmptyEntries)
                else
                    [||]
            with _ -> [||])
        |> Seq.choose (fun s -> match Int32.TryParse s with true, n when n > 0 -> Some n | _ -> None)
        |> Seq.distinct
        |> List.ofSeq
    with _ -> []

let private signalLinux (pid: int) (sigNum: int) =
    if not Platform.isWindows && pid > 0 then
        try
            Native.kill(pid, sigNum) |> ignore
        with _ -> ()

/// How long Stop() waits for a graceful shutdown (QUIT to engines + VRAM release) before forcing termination.
let private stopGraceMs = 15000

let private startInfo (script: string) (args: string seq) =
    let si = ProcessStartInfo(Places.python, WorkingDirectory = Places.app, UseShellExecute = false)
    // The bundled Python sees its own packages only: not a Python installed on the PC (PYTHONHOME, PYTHONPATH) nor the
    // user's site-packages.  It has no ._pth file, which would also leave the script's folder off sys.path (setup.py
    // imports serve/ from beside it, tools/ their neighbours).
    si.Environment.Remove "PYTHONHOME" |> ignore
    si.Environment.Remove "PYTHONPATH" |> ignore
    si.Environment["PYTHONNOUSERSITE"] <- "1"
    si.ArgumentList.Add script
    for a in args do
        si.ArgumentList.Add a
    si

/// `script` (setup.py, chat.py, tools/image/install.py) on this console, interactive as on Linux; its exit code.
let runOnConsole (script: string) (args: string seq) =
    use p = Process.Start(startInfo script args)
    p.WaitForExit()
    p.ExitCode

/// A run the window follows on a page: its answers and its end.
type IRun =
    /// The answer to an Ask, one line.
    abstract Answer: string -> unit
    /// Ends the run and what it started (the server and its engine).
    abstract Stop: unit -> unit

/// setup.py --json with `args` (or `script`, another of the app's scripts that speaks setup.py's --json:
/// tools/image/install.py): each line to `onMessage` (on a thread of its own), the exit code to `onExit` once both
/// streams have ended.
type Run(script: string, args: string seq, onMessage: Protocol.Message -> unit, onExit: int -> unit) =
    let si = startInfo script (Seq.append [ "--json" ] args)
    do
        si.RedirectStandardInput <- true
        si.RedirectStandardOutput <- true
        si.RedirectStandardError <- true
        si.CreateNoWindow <- true
        si.StandardOutputEncoding <- UTF8Encoding false
        si.StandardErrorEncoding <- UTF8Encoding false
        si.StandardInputEncoding <- UTF8Encoding false
        // Python's own streams in UTF-8 (the console's code page otherwise: 932 on a Japanese Windows)
        si.Environment["PYTHONIOENCODING"] <- "utf-8"
        si.Environment["PYTHONUTF8"] <- "1"
        // Tell serve/server.py (which inherits this redirected stdin pipe through setup.py) to shut down cleanly when
        // the launcher closes stdin on Stop().
        si.Environment["XESTRATA_STOP_ON_STDIN_EOF"] <- "1"

    let proc = Process.Start si
    let mutable jobHandle = attachJob proc
    let mutable stoppedByUser = 0
    let mutable stopStarted = 0

    let closeJob () =
        let h = Interlocked.Exchange(&jobHandle, 0n)
        if h <> 0n then
            try
                Native.CloseHandle h |> ignore
            with _ -> ()

    let forceKill () =
        let h = Interlocked.Exchange(&jobHandle, 0n)
        if h <> 0n then
            try
                Native.TerminateJobObject(h, 0u) |> ignore
            with _ -> ()
            try
                Native.CloseHandle h |> ignore
            with _ -> ()
        if not Platform.isWindows then
            try
                if not proc.HasExited then
                    for child in directChildren proc.Id do
                        signalLinux child Native.SIGKILL
            with _ -> ()
        try
            if not proc.HasExited then
                proc.Kill true
        with :? InvalidOperationException | :? ComponentModel.Win32Exception ->
            ()

    let pump (reader: IO.StreamReader) (wrap: string -> Protocol.Message) =
        Task.Run(fun () ->
            let mutable line = reader.ReadLine()
            while not (isNull line) do
                onMessage (wrap line)
                line <- reader.ReadLine())

    let out = pump proc.StandardOutput Protocol.parse
    let err = pump proc.StandardError Protocol.Log

    do
        Task
            .WhenAll(out, err)
            .ContinueWith(fun (_: Task) ->
                proc.WaitForExit()
                closeJob ()
                onExit proc.ExitCode)
        |> ignore

    /// True once Stop() has been called on this run (so the window treats the resulting exit as a user stop).
    member _.StoppedByUser = Volatile.Read(&stoppedByUser) <> 0

    /// The answer to an Ask, one line.
    member _.Answer(answer: string) =
        proc.StandardInput.WriteLine answer
        proc.StandardInput.Flush()

    /// Ends setup and what it started (the server and its engine): asks for a graceful shutdown first, then forces
    /// termination of the whole process tree if it does not exit in time.
    member _.Stop() =
        Interlocked.Exchange(&stoppedByUser, 1) |> ignore
        if Interlocked.CompareExchange(&stopStarted, 1, 0) <> 0 then () else
        try
            proc.StandardInput.Close()
        with _ -> ()
        let hadChildren =
            if Platform.isWindows then false else
            try
                if proc.HasExited then false else
                let children = directChildren proc.Id
                if not children.IsEmpty then
                    for pid in children do
                        signalLinux pid Native.SIGTERM
                    true
                else
                    signalLinux proc.Id Native.SIGTERM
                    false
            with _ -> false
        Task.Run(fun () ->
            try
                if not proc.HasExited then
                    let deadline = Environment.TickCount64 + int64 stopGraceMs
                    let mutable sentParentTerm = not hadChildren
                    while not proc.HasExited && Environment.TickCount64 < deadline do
                        if not Platform.isWindows && not sentParentTerm then
                            if (directChildren proc.Id).IsEmpty then
                                if not (proc.WaitForExit 500) then
                                    signalLinux proc.Id Native.SIGTERM
                                    sentParentTerm <- true
                            else
                                proc.WaitForExit 200 |> ignore
                        else
                            proc.WaitForExit 200 |> ignore
                    if not proc.HasExited then
                        forceKill ()
            with _ ->
                forceKill ())
        |> ignore

    member _.HasExited = proc.HasExited

    interface IRun with
        member this.Answer answer = this.Answer answer
        member this.Stop() = this.Stop()

    new(args: string seq, onMessage: Protocol.Message -> unit, onExit: int -> unit) =
        Run(Places.setupPy, args, onMessage, onExit)

/// The messages of a short run that asks nothing (--describe, --check-update), and its exit code.
let collect (args: string seq) : Task<Protocol.Message list * int> =
    let done' = TaskCompletionSource<Protocol.Message list * int>()
    let messages = Collections.Concurrent.ConcurrentQueue<Protocol.Message>()
    Run(args, messages.Enqueue, (fun code -> done'.SetResult(List.ofSeq messages, code))) |> ignore
    done'.Task

/// How the window reaches setup: the short runs that ask nothing, and the runs of `script` it follows on a page (the
/// launcher's tests give canned ones).
type Access =
    { Collect: string list -> Task<Protocol.Message list * int>
      Start: string -> string list -> (Protocol.Message -> unit) -> (int -> unit) -> IRun }

/// setup.py itself, through the bundled Python.
let real =
    { Collect = collect
      Start = fun script args onMessage onExit -> Run(script, args, onMessage, onExit) :> IRun }
