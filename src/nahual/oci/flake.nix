{
  description = "Pinned Nahual model applications as self-contained OCI archives";

  inputs = {
    dinov2.url = "github:afermg/dinov2/39fe80f0d6e77609d63aab6923863f024e48d6f4";
    dinov2.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    vit.url = "github:afermg/nahual_vit/9b1bf63b16cc418e62ff78ed7293d295e59896ee";
    vit.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    subcell.url = "github:afermg/SubCellPortable/e931c94e329367ae3b85a55ebeaa8564f41af1c2";
    subcell.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    cellpose.url = "github:afermg/cellpose/3cea282f0432a2e6c8d59d216b73cd5a779594ea";
    cellpose.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    unidino.url = "github:afermg/uniDINO/7f834883000299f66b892f5e59f35f632d6fac3c";
    unidino.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    charm.url = "github:afermg/nahual_charm_features/364008aa427f958859baff47d7d3284f8952161d";
    charm.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    scdino.url = "github:afermg/scDINO/c96967d665d3b5fda1f6872992ae1f3822f62f9d";
    scdino.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    dinov3.url = "github:afermg/dinov3/acf69e5db22864940c69d1b8f3c20c720d2d16ed";
    dinov3.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    instanseg.url = "github:afermg/instanseg/ad54e63a025da66eaaaef1c7cad8885df6a9a1e8";
    instanseg.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    embedseg.url = "github:afermg/EmbedSeg/edc3a8f2df90683c7cf376b0301c0749b0dfeb96";
    embedseg.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    trackastra.url = "github:afermg/trackastra/249f90401b045e1a15fffed76c5ab374b8fad173";
    trackastra.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    channelsformer.url = "github:afermg/ChannelSFormer/432f6be6262e77892127f783074e709faf5f85ce";
    channelsformer.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    deepprofiler.url = "github:afermg/DeepProfiler/c6a40cd8b66817b608b51de9074c4cd9fb202685";
    deepprofiler.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    megaseg.url = "github:afermg/allencell-segmenter-ml/cdc547745b2ea214b5bfb3bafccc55554dda1968";
    megaseg.inputs.nahual-flake.url = "github:afermg/nahual/56aa3fe1c36fe891a933a76d05db6fca2c3673f1";
    baby.url = "github:afermg/baby/00c926d4ae9c1d3e108bc3009e9e33b1d6f230eb";
  };

  outputs =
    inputs:
    let
      system = "x86_64-linux";
      # One pinned image/Nix toolchain; model apps retain their own locked
      # dependencies (including BABY's older nixpkgs).
      pkgs = import inputs.dinov2.inputs.nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };
      mkImage =
        name: repository: upstream:
        import ./image.nix {
          inherit pkgs name;
          # Keep only the weight-free default app except for ViT's two named
          # variants. Nix, not a model-specific shell dispatcher, selects apps.
          apps =
            if name == "baby" then
              import ./baby.nix { inherit pkgs upstream system; }
            else if name == "vit" then
              {
                inherit (upstream.apps.${system}) morphem openphenom;
              }
            else
              {
                default = upstream.apps.${system}.default;
              };
          # uniDINO imports source.dino from its repository. Keep safe-path mode
          # while providing the required import root explicitly.
          pythonPath = if name == "unidino" then upstream.outPath else null;
          source = "https://github.com/${repository}";
          revision = upstream.rev;
          nahualRevision = if name == "baby" then null else upstream.inputs.nahual-flake.rev;
          port = if name == "baby" then 5101 else 5555;
          cmd =
            if name == "vit" then
              [
                "morphem"
                "tcp://0.0.0.0:5555"
              ]
            else if name == "baby" then
              [
                "default"
                "--port"
                "5101"
                "--njobs"
                "1"
              ]
            else
              [
                "default"
                "tcp://0.0.0.0:5555"
              ];
        };
    in
    {
      packages.${system} = {
        dinov2 = mkImage "dinov2" "afermg/dinov2" inputs.dinov2;
        vit = mkImage "vit" "afermg/nahual_vit" inputs.vit;
        subcell = mkImage "subcell" "afermg/SubCellPortable" inputs.subcell;
        cellpose = mkImage "cellpose" "afermg/cellpose" inputs.cellpose;
        # Only the weight-free default app, NEVER apps.pretrained/weights.
        unidino = mkImage "unidino" "afermg/uniDINO" inputs.unidino;
        charm = mkImage "charm" "afermg/nahual_charm_features" inputs.charm;
        scdino = mkImage "scdino" "afermg/scDINO" inputs.scdino;
        dinov3 = mkImage "dinov3" "afermg/dinov3" inputs.dinov3;
        instanseg = mkImage "instanseg" "afermg/instanseg" inputs.instanseg;
        embedseg = mkImage "embedseg" "afermg/EmbedSeg" inputs.embedseg;
        trackastra = mkImage "trackastra" "afermg/trackastra" inputs.trackastra;
        channelsformer = mkImage "channelsformer" "afermg/ChannelSFormer" inputs.channelsformer;
        deepprofiler = mkImage "deepprofiler" "afermg/DeepProfiler" inputs.deepprofiler;
        megaseg = mkImage "megaseg" "afermg/allencell-segmenter-ml" inputs.megaseg;
        baby = mkImage "baby" "afermg/baby" inputs.baby;
      };
    };
}
