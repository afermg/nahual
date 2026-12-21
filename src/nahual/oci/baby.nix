# Keep BABY's locked Python/package sources and TensorFlow version, but use the
# official wheel via Nixpkgs' binary recipe instead of rebuilding TensorFlow,
# NCCL, and MPI from source. No pip or dependency resolution runs at startup.
{
  pkgs,
  upstream,
  system,
}:
let
  python = upstream.py311.${system};
  tensorflow =
    (python.pkgs.tensorflow-bin.override {
      tensorflow-estimator-bin = python.pkgs.tensorflow-estimator;
    }).overridePythonAttrs
      (old: {
        version = "2.13.0";
        src = pkgs.fetchurl {
          url = "https://files.pythonhosted.org/packages/ed/30/310fee0477ce46f722c561dd7e21eebca0d1d29bdb3cf4a2335b845fbba4/tensorflow-2.13.0-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl";
          sha256 = "19ee67901702b26787ad685cca65730c163c101c0c2f238a2584d714e0fa8c25";
        };
        # JAX is optional to TensorFlow and absent from the original source build.
        propagatedBuildInputs = builtins.filter (p: (p.pname or "") != "jax") old.propagatedBuildInputs;
      });
  # ImageIO's optional codec test dependencies drag in a full CUDA OpenCV
  # build. Keep its runtime unchanged; validate image I/O through BABY's HTTP
  # segmentation test instead of rebuilding unrelated codec test fixtures.
  imageio = python.pkgs.imageio.overridePythonAttrs (_: {
    doCheck = false;
  });
  baby = upstream.packages.${system}.baby.override {
    inherit tensorflow imageio;
    scikitimage = python.pkgs.scikitimage.override { inherit imageio; };
  };
in
{
  default = {
    type = "app";
    program = "${baby}/bin/baby-phone";
  };
}
