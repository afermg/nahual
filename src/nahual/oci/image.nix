{
  pkgs,
  name,
  program,
  source,
  revision,
  nahualRevision,
  pythonPath ? null,
  port ? 5555,
  cmd ? [ "tcp://0.0.0.0:5555" ],
}:
let
  entrypoint = pkgs.writeShellScriptBin "nahual-${name}" ''
    exec ${program} "$@"
  '';
in
pkgs.dockerTools.buildLayeredImage {
  name = "nahual/${name}";
  tag = "local";
  created = "1970-01-01T00:00:01Z";
  contents = [
    entrypoint
    pkgs.cacert
  ];
  extraCommands = ''
    mkdir -p tmp/nahual
    chmod 1777 tmp tmp/nahual
  '';
  config = {
    Entrypoint = [ "${entrypoint}/bin/nahual-${name}" ];
    Cmd = cmd;
    ExposedPorts."${toString port}/tcp" = { };
    WorkingDir = "/tmp/nahual";
    Env = pkgs.lib.optional (pythonPath != null) "PYTHONPATH=${pythonPath}" ++ [
      "HOME=/tmp/nahual"
      "PYTHONUNBUFFERED=1"
      "PYTHONDONTWRITEBYTECODE=1"
      "PYTHONSAFEPATH=1"
      "SSL_CERT_FILE=${pkgs.cacert}/etc/ssl/certs/ca-bundle.crt"
      # CDI selects devices explicitly; do not activate legacy GPU hooks.
      "NVIDIA_VISIBLE_DEVICES=void"
      "NVIDIA_DRIVER_CAPABILITIES=compute,utility"
      "LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu:/run/opengl-driver/lib"
    ];
    Labels = {
      "org.opencontainers.image.title" = "Nahual ${name}";
      "org.opencontainers.image.source" = source;
      "org.opencontainers.image.revision" = revision;
    }
    // pkgs.lib.optionalAttrs (nahualRevision != null) {
      "org.nahual.protocol.revision" = nahualRevision;
    };
  };
}
