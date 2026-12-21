{
  pkgs,
  name,
  apps,
  source,
  revision,
  nahualRevision,
  pythonPath ? null,
  port ? 5555,
  cmd ? [
    "default"
    "tcp://0.0.0.0:5555"
  ],
}:
let
  # Resolve upstream applications once, at build time. The input-free runtime
  # flake retains their store references, so nix run works offline and needs
  # neither GitHub access nor a host store, daemon, or dependency rebuild.
  runtimeFlake = pkgs.writeTextDir "flake.nix" ''
    { outputs = { self }: builtins.fromJSON ${
      builtins.toJSON (
        builtins.toJSON {
          apps.${pkgs.stdenv.hostPlatform.system} = apps;
        }
      )
    }; }
  '';
  entrypoint = pkgs.writeShellScriptBin "nahual-run" ''
    app="$1"
    shift
    exec ${pkgs.nix}/bin/nix run --offline --no-write-lock-file \
      "path:${runtimeFlake}#$app" -- "$@"
  '';
in
pkgs.dockerTools.buildLayeredImage {
  name = "nahual/${name}";
  tag = "local";
  created = "1970-01-01T00:00:01Z";
  includeNixDB = true;
  contents = [
    entrypoint
    pkgs.nix
    pkgs.cacert
    pkgs.dockerTools.fakeNss
  ];
  extraCommands = ''
    mkdir -p tmp/nahual
    chmod 1777 tmp tmp/nahual
  '';
  config = {
    Entrypoint = [ "${entrypoint}/bin/nahual-run" ];
    Cmd = cmd;
    ExposedPorts."${toString port}/tcp" = { };
    WorkingDir = "/tmp/nahual";
    Env = pkgs.lib.optional (pythonPath != null) "PYTHONPATH=${pythonPath}" ++ [
      "HOME=/tmp/nahual"
      "USER=root"
      "NIX_REMOTE=local"
      "NIX_CONFIG=experimental-features = nix-command flakes\nbuild-users-group ="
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
      "org.nahual.runtime" = "nix-offline-v1";
    }
    // pkgs.lib.optionalAttrs (nahualRevision != null) {
      "org.nahual.protocol.revision" = nahualRevision;
    };
  };
}
