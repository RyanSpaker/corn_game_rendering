{
  description = "Rust environment example";

  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
    flake-utils.url = "github:numtide/flake-utils";
    fenix.url = "github:nix-community/fenix/monthly";
    fenix.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs = inputs: with inputs; flake-utils.lib.eachDefaultSystem (system:
  let
    rustpkgs = fenix.packages.${system}.complete.toolchain;
    pkgs = import nixpkgs { 
      inherit system;
      config.allowUnfree = true; 
    };
    libraries = with pkgs; [
      libX11  libXcursor libXi libXrandr
      libxkbcommon 
      alsa-lib 
      udev
      vulkan-tools vulkan-headers vulkan-loader vulkan-validation-layers
      wayland
    ];
    nativeBuildInputs = with pkgs; [
      pkg-config
      # for deps that need to compile c via clang
      llvmPackages.clang
      llvmPackages.bintools

      rustpkgs
      rust-analyzer
      wgsl-analyzer
      mold
      sccache

      nixd
      perf
    ] ++ libraries;
  in {
    formatter = pkgs.nixpkgs-fmt;

    devShells.default = pkgs.mkShell{
      name = "rust environment";

      inherit nativeBuildInputs;

      # needed for rust-analyzer
      RUST_SRC_PATH = "${rustpkgs}/lib/rustlib/src/rust/library";
      LIBCLANG_PATH = "${pkgs.llvmPackages.libclang.lib}/lib";
      LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath libraries;
      CARGO_PROFILE_DEV_CODEGEN_BACKEND = "cranelift";
    };
  });
}
