{
  description = "brain.h - C library with Makefile";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = nixpkgs.legacyPackages.${system};
      in
      {
        packages.default = pkgs.stdenv.mkDerivation {
          pname = "brain";
          version = "0.1.0";
          src = ./.;

          nativeBuildInputs = with pkgs; [
            pkg-config
          ];

          buildInputs = with pkgs; [
            # Add C library dependencies here (e.g., zlib, openssl)
          ];

          makeFlags = [ "PREFIX=$(out)" ];
        };

        devShells.default = pkgs.mkShell {
          inputsFrom = [ self.packages.${system}.default ];

          packages = with pkgs; [
            clang-tools
            bear
          ] ++ lib.optionals stdenv.hostPlatform.isLinux [
            gdb
            valgrind
          ] ++ lib.optionals stdenv.hostPlatform.isDarwin [
            lldb
          ];
        };
      }
    );
}
