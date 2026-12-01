# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Pinned Hugging Face manifests for ERNIE-5.5-Flash-Preview distributions.

Three distributions are pinned with exact byte sizes and SHA-256 digests:
- baidu/ERNIE-5.5-Flash-Preview (official MXFP4 safetensors, 128 shards + FlashIndexer)
- peasantsmith/ERNIE-5.5-Flash-Preview-Maya-GGUF (Maya-XS/S/M + drafter)
- IndrasMirror/ERNIE-5.5-Flash-XQ-Uncensored (10-part auto-joined abliterated GGUF + tokenizer)
"""
from __future__ import annotations

MXFP4_REPO = "baidu/ERNIE-5.5-Flash-Preview"
MXFP4_REV = "ace1100dcde7bf4eb06add6ae11ce4f43a11ddfe"
MXFP4_FILES: dict[str, tuple[int, str]] = {
    "model-00001-of-00128.safetensors": (
        1648361616, "a4560dca8132234c9a951481f5bc9081ed9d3efa4f298eb4b5f736fe99bc6a3b",
    ),
    "model-00002-of-00128.safetensors": (
        942980496, "d7c74e3699599b2c8fbffa01d24e1ee8f9b042dbb89af0ba86e8adbdad76f0fd",
    ),
    "model-00003-of-00128.safetensors": (
        1296981768, "96415a874561bebabdd9385671211b0d78990af46cb35b2e8631d9ccc176ae74",
    ),
    "model-00004-of-00128.safetensors": (
        1296981616, "6f522e988fc6f7070db8f5ddfdf54243d6f72919595ca44ef0a6d2c22421488a",
    ),
    "model-00005-of-00128.safetensors": (
        1294023008, "4c0e4118d21e6ec64209984e9d7435f01423c0ab6d34e2a7353c1e89af0fee58",
    ),
    "model-00006-of-00128.safetensors": (
        1296981776, "5105b72ea844376c37f41a96084d6a0a26d0eee1d44e076160fc0c78f44c3e0d",
    ),
    "model-00007-of-00128.safetensors": (
        1305147088, "d2db383019848c20a4550ad05ffe869ed0973dd25b395c4dd12449b66911b7e2",
    ),
    "model-00008-of-00128.safetensors": (
        1288086016, "d4c7791484b30785c1b18b7af3051d7569c89949683fd96ddfb3a39b5601873a",
    ),
    "model-00009-of-00128.safetensors": (
        1294753272, "5281819a7a8d31cba0fe9439bdad47ff08550eea427f34f2a5602821bbfd6bfd",
    ),
    "model-00010-of-00128.safetensors": (
        1296251360, "dfa0b8dafad56f064bec988c0aba33a005c93849b479164aede0e4208538e201",
    ),
    "model-00011-of-00128.safetensors": (
        1296981760, "e9713d4e534c488db94eeba1573824d99783cd27a27bda7769cf04b37ee7e318",
    ),
    "model-00012-of-00128.safetensors": (
        1294753288, "3d646d13c4181c0f2c93c4f90dbdcb97c68e450946d96f17152d668538642cdc",
    ),
    "model-00013-of-00128.safetensors": (
        1296251360, "227bedb9dedc9b57db165d91db292378cd7f47154d517daf9d77080a68a6b261",
    ),
    "model-00014-of-00128.safetensors": (
        1296981768, "8df3607d1a043f524301d411b25efdaadd18fe3f6d7fe18e819d5f7005752ab7",
    ),
    "model-00015-of-00128.safetensors": (
        1296981752, "d0051937238741914a5377806c1dd15dea6b36f8497e9b0c2b1a3b340f7660c2",
    ),
    "model-00016-of-00128.safetensors": (
        1294022880, "85c85b2e94f2f36315773e498eb5299849a723c31a3f83e1d326a8980e3aa6d9",
    ),
    "model-00017-of-00128.safetensors": (
        1296981776, "18c121e543d67ba5cdb2740f62de67d357dd334034fb1d91e999ef99b0f3dfa3",
    ),
    "model-00018-of-00128.safetensors": (
        1296981488, "2c746fe3ad69b91ba9e7ca6d94af2afaf84a4bffe3f4be8bbd53b8323a12e43e",
    ),
    "model-00019-of-00128.safetensors": (
        1296251632, "e3bdc1fb84634ada273f2b67fea49de3ac1faa2bf362a8084825cc83efbf81e3",
    ),
    "model-00020-of-00128.safetensors": (
        1294753272, "d4efc5290d66dac95e96c6e298b395c31313d6b49ccfd94270d00dfea84eccea",
    ),
    "model-00021-of-00128.safetensors": (
        1297433520, "4fc562b33e1ea4c35500ec2d8bf6d6dae18cd0bd57b8423f8405fb48bb06dd15",
    ),
    "model-00022-of-00128.safetensors": (
        1294753280, "0bbb0ca09e96bc11bccbc451badb0dea7bf9aad352c072ab6f0210a706fb9150",
    ),
    "model-00023-of-00128.safetensors": (
        1296981768, "54ebffa3f62a7996d8fae72a6af55712aacb569b3ead35a15d8c587d10065a6e",
    ),
    "model-00024-of-00128.safetensors": (
        1296251360, "69d3878a55caa7cfa2098ca89fa5b3fcac942544ae715e4f14bddc24195088d6",
    ),
    "model-00025-of-00128.safetensors": (
        1294753272, "ff33031825504266fa8bc35f04f4738a6aa739e0f32c2b7bd64a8b2ef21efed6",
    ),
    "model-00026-of-00128.safetensors": (
        1296981776, "4e992224425aa195b0dc9f0075b893c07777382c1977b960d2cbcecdd44fec35",
    ),
    "model-00027-of-00128.safetensors": (
        1296251928, "aa6c44760d5691de638d3e02bba0786274c7ded51b7b590a432968aa797d2347",
    ),
    "model-00028-of-00128.safetensors": (
        1296982928, "0f172665143a0344a95926d665c2d46603838324841fa459605cad1679e5a4c9",
    ),
    "model-00029-of-00128.safetensors": (
        1294754296, "7b9bb3cfffc47881b4fff9d75a6de669bc601447814b7be363cecc3bd238bf17",
    ),
    "model-00030-of-00128.safetensors": (
        1296252544, "085f5f868800ec6effaa24912109e6c14fc1978e1bb8593b1dc5401e9d4b7eab",
    ),
    "model-00031-of-00128.safetensors": (
        1296982944, "6992c7130711479c093ab45af0ec70912601f986ac5092062c1c5e877f71d499",
    ),
    "model-00032-of-00128.safetensors": (
        1280499272, "70ef78d2d4656225e5958d50476b7a76a4336c28d5376fbd42bf55bcc9636090",
    ),
    "model-00033-of-00128.safetensors": (
        1310507544, "b1063307627dfe09686b04384268616d988b00baffef1d2dc4618dbac4516fda",
    ),
    "model-00034-of-00128.safetensors": (
        1296982928, "d37a9f3c531d7991c1c6d1a839185ba79bfcd02013e28212ddb06d49f5f211df",
    ),
    "model-00035-of-00128.safetensors": (
        1296252416, "9c4c73b4f1d9db3897c1a8ab7ba94e2daf4e0ed5e0b4bbd5ce9b63b00d893e57",
    ),
    "model-00036-of-00128.safetensors": (
        1294754440, "80353c58502f9801893c530847c56d4dc03569087eb6fcd2a17def8c7022ae05",
    ),
    "model-00037-of-00128.safetensors": (
        1296982928, "9b3f000de356ae3f225184fb5e310931b3545bda7df098ae5ccee288d02a4028",
    ),
    "model-00038-of-00128.safetensors": (
        1296252416, "464b5d49057ae7305e8a3bf8ddba8c21e927ea4e7bcde157b9aaf6b28e3fb998",
    ),
    "model-00039-of-00128.safetensors": (
        1296982928, "9e3e21e2a4dca0e0a1cb72a142730bff2bfc89a0cbf9325efddc56c63404ff50",
    ),
    "model-00040-of-00128.safetensors": (
        1294754424, "10838e0867b52d429f821ff58225e5585926f35ceb9dbf2f8a792f1e27d5c1f9",
    ),
    "model-00041-of-00128.safetensors": (
        1297434576, "2646c3a52f0e49a2e21189441cb0cb2641b92f62378968394593b5d1916699e2",
    ),
    "model-00042-of-00128.safetensors": (
        1294754448, "c438998d7e4bd9836042ecda929587fd43da663a9b576c90ae7eb5bea7c0c1eb",
    ),
    "model-00043-of-00128.safetensors": (
        1296982672, "2e32b8a490403fbb94b2cf41b6efc0d26481e1bf9b58e27930314ede395c403d",
    ),
    "model-00044-of-00128.safetensors": (
        1296252672, "f356bfaeab0f1fb88feeef4e31d017d93f1a6c4d71f04b2492b6615f582149f6",
    ),
    "model-00045-of-00128.safetensors": (
        1294754432, "244ca9fcb5f13dae198cce683c80db77f4fb63383a74a5fcc4fa7f1ec65db53e",
    ),
    "model-00046-of-00128.safetensors": (
        1296252416, "f3b050c5d661ff5590711224f888c9419f7490d90ddae3e7acdcfa305c84fd89",
    ),
    "model-00047-of-00128.safetensors": (
        1296982944, "02386e65ebde4b9b73c5c58b2e3d51e0eb87615194b6fcd6b8106bd2c92f77e9",
    ),
    "model-00048-of-00128.safetensors": (
        1294754432, "226dd24977cfce7782d0c4c696ed0ed857bfe78dfcd8ff208fd93efbd87e0d0d",
    ),
    "model-00049-of-00128.safetensors": (
        1296252416, "5f017d758a6704226c52532c354f758c4c9e55d4736f89f44bc74e7c8f7c1118",
    ),
    "model-00050-of-00128.safetensors": (
        1296982928, "d1be07e693aca7bd35ece0d5efc341a26ec7e9d1806fa9d226005f955bb3b6e4",
    ),
    "model-00051-of-00128.safetensors": (
        1296982936, "4c948e02c6b92335f9e95438479acf3fb8127afcb2854fee1fd1d44363b83d35",
    ),
    "model-00052-of-00128.safetensors": (
        1296252416, "d16c7e754f8b270b982487facfb710ff9901c182fa158fd5eb0e76ca62d97e0a",
    ),
    "model-00053-of-00128.safetensors": (
        1294754432, "7ad986fafec4a3f95faa706c98d2e9a3b3b3728eff5e2e3dacc83f24b49e5526",
    ),
    "model-00054-of-00128.safetensors": (
        1296982800, "79764c32e01b05333dc5afeb63c2f489e9b959ec7fcb9f3563bdaf73e05df9a5",
    ),
    "model-00055-of-00128.safetensors": (
        1296252536, "496a729c9b08d096e5532973a4a72e16c8d812ec659ea70a7d8595a4da3ecadc",
    ),
    "model-00056-of-00128.safetensors": (
        1294754448, "4ae37a2204f72734b00a25f625250515c431f6b17e4aea566d0c1094e1e95b3f",
    ),
    "model-00057-of-00128.safetensors": (
        1291641752, "783d02fa2d08e3af440042f149fbbb07dc70353076a0ed5150332748f742c1c8",
    ),
    "model-00058-of-00128.safetensors": (
        1301593568, "2900b19883288c1ad75913991345c6a0680f579386955a09eda2cdbcde0a4b70",
    ),
    "model-00059-of-00128.safetensors": (
        1294754432, "4b8d8b217f273800a79b1b6005aa67ba6a1700d88dd642818ee9c394ef6b1dba",
    ),
    "model-00060-of-00128.safetensors": (
        1297434568, "fe852e1ae6e15c81ff81d71f7a206c2f968c9bf91e252ae3b7794e204750ea0c",
    ),
    "model-00061-of-00128.safetensors": (
        1294754448, "9938a70210b1ad5d0e7aac735495f69e5f7ad1563d369ea0c8711624e9bbcea2",
    ),
    "model-00062-of-00128.safetensors": (
        1296982928, "41b256bf872bc7375465482449f130f0471dbe4306a61fcc7eee155973834943",
    ),
    "model-00063-of-00128.safetensors": (
        1296252416, "518feae8d2d0e235a600ee0419062798b4623482e1123ad60555f18fd7603bb7",
    ),
    "model-00064-of-00128.safetensors": (
        1296982928, "96c5042a8802fa6575069327045aa173a15f2974f022bb2b1462b3030b7346d7",
    ),
    "model-00065-of-00128.safetensors": (
        1294754432, "b425207b9f6237a8ec88ee7a7ed839c00e549c062d3b7507dac16064ba20fb96",
    ),
    "model-00066-of-00128.safetensors": (
        1296252416, "efbd9bde90e71eb6b4d11a56733decf0766aabfa3606516302d3d7c2b69309b9",
    ),
    "model-00067-of-00128.safetensors": (
        1296982936, "e9a969be979c7a1eb0f49e9e8664619ef09d0bddb8250f397aab6752ab97392c",
    ),
    "model-00068-of-00128.safetensors": (
        1294754192, "a749a93008cbf65107268fcd06e2c65ecce068fe419382090fa60a036bcc4b90",
    ),
    "model-00069-of-00128.safetensors": (
        1296252656, "2d810b575918291bafb49ee001111d398ea3f94b365137b4cd62470bc1036cb5",
    ),
    "model-00070-of-00128.safetensors": (
        1296982928, "025446437a42bbbe86108597f1794f8c48552dfe1427a5d3313ecdf56428ac0f",
    ),
    "model-00071-of-00128.safetensors": (
        1296252416, "21a2ecd8aa8d2f4e6ad691ebed6a4f262c149fb9091b6250dd9eee3946b1862c",
    ),
    "model-00072-of-00128.safetensors": (
        1294754448, "bc6fda2afd22fd545a8731ab55810464d7e71de838cf6536205bea2904a6a3f6",
    ),
    "model-00073-of-00128.safetensors": (
        1296982928, "e445313dec5eb04b36c93ee84bb706a727d79f839f8ed804e0ed99c976a09e8f",
    ),
    "model-00074-of-00128.safetensors": (
        1296252416, "b64f92a89025d76609eb2eea5d974f51a832db98069f5deb74924ffb7e9bc449",
    ),
    "model-00075-of-00128.safetensors": (
        1296982928, "c89aa257268b26c9173d06ef5c0598d5df1518e5fc1d26cff35276397a3bf399",
    ),
    "model-00076-of-00128.safetensors": (
        1294754440, "d305ccd0c545e281dc95075d6677be52d56be78cd2b1d5a68b9eca85d0f2dc77",
    ),
    "model-00077-of-00128.safetensors": (
        1296252416, "09db79e675f123e907d5372ea105e0f75931cec3b8a88eccdfb49545250273b9",
    ),
    "model-00078-of-00128.safetensors": (
        1296982928, "b82ab8729efe72b06d8e17501d8a2a182de1a70e9aa6e181a9698b42d9b77a99",
    ),
    "model-00079-of-00128.safetensors": (
        1294754320, "8b0df7648a9a3681def3676411d0d79a946df67c347914ebfef46835a662150b",
    ),
    "model-00080-of-00128.safetensors": (
        1297434688, "7a0743b1114285a01aca6e804772dc9650ac0ffed4f3ae3eba9d3d9cf7bce3f7",
    ),
    "model-00081-of-00128.safetensors": (
        1294754440, "2ec51050cb00a15675aa5b297ad753edf96cf5a73ae18ca52384ef9019d96ce6",
    ),
    "model-00082-of-00128.safetensors": (
        1298978600, "dd0d0ec00b7736d3d118ed68adc845dde6780f362ad3bc5b9d9bd4e1d1f7e4d0",
    ),
    "model-00083-of-00128.safetensors": (
        1294256704, "7d6170fe36d08ecf2f8211aff76689972818841e9201fb39081ac24e50dccbab",
    ),
    "model-00084-of-00128.safetensors": (
        1296982928, "034a43bf31982411a8cef55f74af259386bdbf740f2dffd167f1b1fbb93252cc",
    ),
    "model-00085-of-00128.safetensors": (
        1294023920, "c01a67f2cb41bc07d16b6ad5cc18a21c446ee309441bca776d353d0dadf4e727",
    ),
    "model-00086-of-00128.safetensors": (
        1296982944, "594cae4c7a0e57505d98bf51fbc11b70be202e2cf9dfbbc1152fcdaba8dea002",
    ),
    "model-00087-of-00128.safetensors": (
        1296982928, "a62073db8e515c21a4abe460f09d1ff67ff786e303baf1912b5eb429590fd026",
    ),
    "model-00088-of-00128.safetensors": (
        1296252416, "341617647286d39333ee9c5131be89b05354bab3f71496d496b1c388cc705129",
    ),
    "model-00089-of-00128.safetensors": (
        1294754432, "159b7c5e921733a23325f678787ff738f2621cb01d27bf15cf0b78eab8b3fe32",
    ),
    "model-00090-of-00128.safetensors": (
        1296982928, "746573dd79aa80a67946243b6d0ebc79092464757e7c41222493f321c3d0e853",
    ),
    "model-00091-of-00128.safetensors": (
        1296252424, "2257b5b8916e5baea1ab7d9ce6c3c1cc7f94e046552156f94594f5a0167bd83d",
    ),
    "model-00092-of-00128.safetensors": (
        1294754432, "d5f369beab88a1e97c64e83d1bbf73861ba8233c0aeadc458c42262db9870f23",
    ),
    "model-00093-of-00128.safetensors": (
        1296982696, "8515a8ac5700154750ed7f9fc546db49f231ab8b79f031ca508ca1ecf37b5166",
    ),
    "model-00094-of-00128.safetensors": (
        1296252648, "4c0419d6650f517bfdfe758145cb1df82bf0dc92ab811b4e76f20e6663c93b54",
    ),
    "model-00095-of-00128.safetensors": (
        1296982928, "2e406eab62fbe2f76b3c41582d94d2386d3f6d8cbadd9a711c284b04e40514ae",
    ),
    "model-00096-of-00128.safetensors": (
        1294023920, "63ab98371a83d4617444132aebcd0be4c2d14aed3d974a3b3f4f4b525c700be2",
    ),
    "model-00097-of-00128.safetensors": (
        1296982944, "6840e185b222ae2f2de92daffc948ea0d8ff3fed9071673ee7c478d394ed6dd9",
    ),
    "model-00098-of-00128.safetensors": (
        1296982928, "de541f7c3f66dc0def708150c4fb4f8b9b443b468e7cce5e3f80edc00f403b30",
    ),
    "model-00099-of-00128.safetensors": (
        1295206080, "b8d18064dcd05e6fe5d6b7fbba0d4d7f7b9935efee38cf713bda8c5561f1889a",
    ),
    "model-00100-of-00128.safetensors": (
        1296982928, "c10e672363481e41abb4dbf6c36e8c3106faee6a84be7e85ceafe48d2443acfa",
    ),
    "model-00101-of-00128.safetensors": (
        1294754448, "9c35c2145971ea8534efbe65fbb1ec946cc9846da7990679660ee1036477a4e7",
    ),
    "model-00102-of-00128.safetensors": (
        1296252416, "875b46c60deafd2a927caf8bc69348beaf60efa6ef1346d9b3a35c83e842daf6",
    ),
    "model-00103-of-00128.safetensors": (
        1296982928, "da94e01d113de4b3e46ec1517b2fca467f2ceb5c9f20fc4187db97463b1b768a",
    ),
    "model-00104-of-00128.safetensors": (
        1294754336, "e2ddec3e1541f4454cf2f09d832f9f464f80571ec258681ae041d4d1a9261143",
    ),
    "model-00105-of-00128.safetensors": (
        1296252512, "53f7d4e9f438fdc9c3e2c3c17fa5bd830c3d5faa4ad72f8eba0ef5a22289298c",
    ),
    "model-00106-of-00128.safetensors": (
        1296982936, "9b2439c39fc5111427c7c449c312455455a89d6acac06d1d640b2be618433086",
    ),
    "model-00107-of-00128.safetensors": (
        1296077280, "c7bbe31875bd1c6efb8cf1acfdf66a6f320ec196a23955e23225eef821543e28",
    ),
    "model-00108-of-00128.safetensors": (
        1297158184, "85b7cb3a36c9b462071f9d5999e00c15d56b0325270ec37f675291e8e71a2264",
    ),
    "model-00109-of-00128.safetensors": (
        1294754432, "b06cf1d2b7e9d989f63b85e28ddfa2846742a2a357f0b3a53b864b35d0262dac",
    ),
    "model-00110-of-00128.safetensors": (
        1296252416, "82842743f986ab02b7606ba03042e239915b2f6c72656e2398cddffe686c2127",
    ),
    "model-00111-of-00128.safetensors": (
        1296982936, "f49a96fd8be542da23dd42f611c38774c60402acbb276db40bd5199db193e793",
    ),
    "model-00112-of-00128.safetensors": (
        1294754432, "bd9aa33d349ff94f8149b7718ac0e49b9e44135387d92a4a096fe5dccf404a3d",
    ),
    "model-00113-of-00128.safetensors": (
        1296252416, "46926bc3ae9426f951e267dc39e79f7c1047e49332dd29a8b46bc71b1577cc98",
    ),
    "model-00114-of-00128.safetensors": (
        1296982928, "182bf646631c63ce9b88ccacb5444f7c123005f7e0a52bf8fdd25ca5f39e7f68",
    ),
    "model-00115-of-00128.safetensors": (
        1294754432, "d75a44e48d2707c6fe5213bec237b865f79b09233a4d89167750e7846baf0e37",
    ),
    "model-00116-of-00128.safetensors": (
        1296252424, "570ba3b2be6bea41b4ad2f20f8fa4e5fe000e7017b22cad0b60fe8155a720031",
    ),
    "model-00117-of-00128.safetensors": (
        1296982928, "75d525683721ecaa0861fcedf540e73e9915dc0b84be71b27ba2cc7a03b3c6d7",
    ),
    "model-00118-of-00128.safetensors": (
        1296982704, "7225181f75a23bebb6411bfc9bfc993e16ec56dfefb6ba3f76088ae60d27e8b5",
    ),
    "model-00119-of-00128.safetensors": (
        1295202656, "26862ff59a13421f7135aef191eaff2b81c9f81a696abb568e74e72203c70259",
    ),
    "model-00120-of-00128.safetensors": (
        1296978272, "e4ae750e7ff980bfb1fab2657828f6e995a68b23ccc518a7afa4b9720b4fa678",
    ),
    "model-00121-of-00128.safetensors": (
        1294281352, "f25f2d75e737c5423215b2d64fd1b09ff802ba7b9e57e2c65dbdf2f5d14bf847",
    ),
    "model-00122-of-00128.safetensors": (
        1296978280, "2f29947b653ac9834b4525e266f0d89ee2303f6132a657e0ab6b1c74c0ef84c4",
    ),
    "model-00123-of-00128.safetensors": (
        1296978272, "70555bc5021951ece45ac6e2738a46b8bdd5f5b79a6727ae63c5cff5956694a4",
    ),
    "model-00124-of-00128.safetensors": (
        1294281352, "25990e9238be7c6f67195c87500c3e6687ebdb01a3134ea67ebf455f565d5ed1",
    ),
    "model-00125-of-00128.safetensors": (
        1296978272, "5e1fb01680f9f40e952125a1c542e2d615062d8367c876136af5232a5819d4ce",
    ),
    "model-00126-of-00128.safetensors": (
        1296978280, "eee754bf1bc1610e975ea29889630f57c820302431d4e005ca14d2c2d26dbcf7",
    ),
    "model-00127-of-00128.safetensors": (
        685902568, "9125b5dfc347934883ffa573cd04d7d5d28fd37beb15bb0df2acb3726d524060",
    ),
    "model-00128-of-00128.safetensors": (
        1905309984, "7ead9b7f648d407f69bdc2b26ff1ad7c2ab824a5f31114473aff34a645654be5",
    ),
    "model.safetensors.index.json": (
        14358932, "8016d3e1997f4183121b775d62fca89f67cb7d946cc3bb531cdfddbe76fdc857",
    ),
    "tokenizer.json": (
        15883304, "20e7c81f36fdfb90db664583fc6426d5c2ac6d6bcaf631c910941a8d8f30f2d9",
    ),
    "flashindexer/flashindexer.safetensors": (
        3148112, "44fd87744c1546365eded8ca9131d6b4e0e250330a824b4a772daae949013fd2",
    ),
    "config.json": (
        4004, "e249f88ab157f4babedfb4bf0f1557577d703c1c8d5e0c61885f0c3e4094f7aa",
    ),
    "generation_config.json": (
        196, "094c1db050f9ed46b7f54628b5bffea633a65ee1a50a6ba292e6c005278d956e",
    ),
    "tokenizer_config.json": (
        326, "3643352cfb6ea8efbd6dd2b1240570e0527ea31c36bc17f8bfdee6970fd1384b",
    ),
}

MAYA_REPO = "peasantsmith/ERNIE-5.5-Flash-Preview-Maya-GGUF"
MAYA_REV = "c05016541c874146dddb9870b022df0dbe6ed54e"
MAYA_DRAFTER: tuple[str, int, str] = (
    "drafter/ERNIE-5.5-Flash-Preview-Maya-XS-draft-head.gguf",
    11048095296,
    "f95722f05f53387c078bb06cec5ed257f0124870b9ceb71e60016f9a60de4fcd",
)
MAYA_MODELS: dict[str, list[tuple[str, int, str]]] = {
    "Maya-XS": [
        ("ERNIE-5.5-Flash-Preview-Maya-XS-IQ1_S-00001-of-00002.gguf", 45019120224,
         "98ef1f52630c848a2b23977a2e655ffdc54675d690e40d5d48290dc8daf403e4"),
        ("ERNIE-5.5-Flash-Preview-Maya-XS-IQ1_S-00002-of-00002.gguf", 20300992576,
         "1af9e9b4a2669dffa572bd4cf526d71953e92555dd2237e9bf931d0be896f892"),
    ],
    "Maya-S": [
        ("ERNIE-5.5-Flash-Preview-Maya-S-IQ2_XXS-00001-of-00002.gguf", 45018545632,
         "7118ed7e7cd5807c7146aba7fa69569b83d4cdc606a874dd5dcca38648c94ece"),
        ("ERNIE-5.5-Flash-Preview-Maya-S-IQ2_XXS-00002-of-00002.gguf", 35837269184,
         "13a5e655ef89de82b4504a90e341d3c6228f4ccde90b77cf65962a34e78672b2"),
    ],
    "Maya-M": [
        ("ERNIE-5.5-Flash-Preview-Maya-M-IQ3_S-00001-of-00003.gguf", 45017681824,
         "b2e221b488b544baf5e2876f91ad76cc1a519f05ded61c853a10ab1641136bdf"),
        ("ERNIE-5.5-Flash-Preview-Maya-M-IQ3_S-00002-of-00003.gguf", 45001486688,
         "902d87ddbd428f3cc755b56763d275faf596104929dad3b1b6bb5eb14b5cf31d"),
        ("ERNIE-5.5-Flash-Preview-Maya-M-IQ3_S-00003-of-00003.gguf", 37359870944,
         "615ae9cec7a541d8d4c4db7f21c7834c310028df539b2d98f1b18dfc25a8c1bf"),
    ],
}

INDRASMIRROR_REPO = "IndrasMirror/ERNIE-5.5-Flash-XQ-Uncensored"
INDRASMIRROR_REV = "b1e06467185943a708d2bb865714877ffe5ff529"
INDRASMIRROR_JOINED = "ERNIE-5.5-Flash-XQ-Uncensored.gguf"
INDRASMIRROR_PARTS: list[tuple[str, int, str]] = [
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-01-of-10", 10737418240,
     "80da4fe00825c19fa24a086e9094ec65b29cddb55d7b11804a70256e4991967e"),
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-02-of-10", 10737418240,
     "87127db923084f0a2e6312a13b8fbc67c00190bf4059dd9828c76a0dc329d4a8"),
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-03-of-10", 10737418240,
     "50e381681cd47744a3a91d4fcf2f67564faf3502fb2b8e59b9012b90bec576a3"),
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-04-of-10", 10737418240,
     "f7dac1569ba1094aed46b5605d7572cac14492ed01344152c4bc5dc62f79c491"),
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-05-of-10", 10737418240,
     "bebe1bc1178777e6d743445791025b86e2b87e17e73632131a8bb15bae9a3dc0"),
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-06-of-10", 10737418240,
     "5f0b2a1e85a26f5a8c3556940002d7befaa029220acc4bf7328db438d22fed47"),
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-07-of-10", 10737418240,
     "f74a30731957931ded7e1a6cac3d03781b14e9d28043b5c59e1321cf1e885647"),
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-08-of-10", 10737418240,
     "f81e4b4d38736245fcbbebe134fc345df8b5478ce05383f7b12d57d400eb7b9d"),
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-09-of-10", 10737418240,
     "46cad9d1ffc9bcf6a972fe78a1ad2b02dfd4ff42a9eb51ea2608b358fb8467e2"),
    ("ERNIE-5.5-Flash-XQ-Uncensored.gguf.part-10-of-10", 3265360896,
     "21983a811ccba2eeb08837ab4059ffdf6385b827ae1535331ddbe233b1ac31aa"),
]
INDRASMIRROR_TOKENIZER: list[tuple[str, int, str]] = [
    ("tokenizer/merges.txt", 2460643,
     "c73e8db21a0fb1dc224b488ec52fd991710109ec6ec8fc8151404467039f7ce2"),
    ("tokenizer/token_type.json", 603648,
     "1bbd5de114d938b1942df0cfa3421fa832e81caea1378d7761e269fed4973f2f"),
    ("tokenizer/tokenizer.json", 568,
     "166748276323ddd69c1c190eacbae19ed13f9d27f1dac6934feb4f070c2f889c"),
    ("tokenizer/vocab.json", 4387566,
     "64fe04efee0c9f6a2660b1e19a9e68a17f87b82fc9d5e6bc8e6c9166fb4b6576"),
]
