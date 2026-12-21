{
  fetchFromGitHub,
  nahual,
  python3,
  runCommand,
  writeShellScriptBin,
}:
let
  wrapper = ../models/phenoprofiler;
  source = fetchFromGitHub {
    owner = "QSong-github";
    repo = "PhenoProfiler";
    rev = "f2dc8af64b3bd87af5b8188026db1cf1026b5111";
    hash = "sha256-FK7CRnb01wYuWDHlx6t12UTTytS6H0x5otiGEEXBTY0=";
  };
  upstream = runCommand "phenoprofiler-inference-source" { } ''
    mkdir -p "$out"
    cp ${source}/{models.py,config.py,LICENSE.txt} "$out/"
    substituteInPlace "$out/models.py" \
      --replace-fail $'\nset_seed(42)\n' $'\n' \
      --replace-fail "model_name='resnet50', pretrained=True" "model_name='resnet50', pretrained=False" \
      --replace-fail 'torch.FloatTensor(C_out, C_in, 1).fill_(0).cuda()' 'self.conv.weight.new_zeros((C_out, C_in, 1))'
  '';
  python = python3.withPackages (ps: [
    nahual
    ps.scikit-image
    ps.timm
    ps.trio
  ]);
  server = writeShellScriptBin "nahual-phenoprofiler" ''
    export PYTHONPATH=${upstream}''${PYTHONPATH:+:$PYTHONPATH}
    exec ${python}/bin/python ${wrapper}/server.py "$@"
  '';
in
{
  package = server;
  app = {
    type = "app";
    program = "${server}/bin/nahual-phenoprofiler";
    meta.description = "Serve PhenoProfiler Cell Painting embeddings over Nahual";
  };
  check = runCommand "phenoprofiler-ipc-check" { } ''
    export PYTHONPATH=${upstream}
    export OMP_NUM_THREADS=2
    ${python}/bin/python ${wrapper}/smoke.py ${server}/bin/nahual-phenoprofiler
    touch "$out"
  '';
}
