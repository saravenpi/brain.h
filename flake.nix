{
  description = "brain.h, a header-only C11 neural network library";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
        lib = pkgs.lib;
        version = "0.2.0";
        src = ./.;
      in
      {
        packages.default = pkgs.stdenv.mkDerivation {
          pname = "brain";
          inherit version src;

          nativeBuildInputs = [ pkgs.gnumake ];

          dontBuild = true;
          doCheck = true;

          checkPhase = ''
            runHook preCheck
            make test
            runHook postCheck
          '';

          installPhase = ''
            runHook preInstall
            make install PREFIX=$out
            runHook postInstall
          '';

          meta = {
            description = "Header-only C11 neural network library";
            homepage = "https://github.com/saravenpi/brain.h";
            license = lib.licenses.mit;
            platforms = lib.platforms.unix;
          };
        };

        checks = {
          default = self.packages.${system}.default;

          sanitizers = pkgs.stdenv.mkDerivation {
            pname = "brain-sanitizers";
            inherit version src;

            nativeBuildInputs = [ pkgs.gnumake ];

            dontBuild = true;

            checkPhase = ''
              runHook preCheck
              make sanitize
              make tsan
              runHook postCheck
            '';

            installPhase = ''
              runHook preInstall
              mkdir -p $out
              touch $out/passed
              runHook postInstall
            '';

            doCheck = true;
          };
        };

        devShells.default = pkgs.mkShell {
          packages = with pkgs; [
            clang
            clang-tools
            gnumake
          ] ++ lib.optionals pkgs.stdenv.hostPlatform.isLinux [
            gdb
            valgrind
          ] ++ lib.optionals pkgs.stdenv.hostPlatform.isDarwin [
            lldb
          ];
        };
      }
    );
}
