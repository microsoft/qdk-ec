set(VCPKG_BUILD_TYPE release)
set(VCPKG_POLICY_MISMATCHED_NUMBER_OF_BINARIES enabled)
vcpkg_check_linkage(ONLY_STATIC_LIBRARY)

# Custom triplets may differ from the host triplet in name only, so compare the
# platform rather than the triplet name.
if(NOT VCPKG_TARGET_ARCHITECTURE STREQUAL "x64"
   OR NOT HOST_TRIPLET MATCHES "^x64-"
   OR (VCPKG_TARGET_IS_WINDOWS AND NOT VCPKG_HOST_IS_WINDOWS)
   OR (VCPKG_TARGET_IS_LINUX AND NOT VCPKG_HOST_IS_LINUX)
   OR (VCPKG_TARGET_IS_OSX AND NOT VCPKG_HOST_IS_OSX))
    message(FATAL_ERROR "qodec supports native x64 builds only")
endif()

vcpkg_from_git(OUT_SOURCE_PATH SOURCE_PATH
    URL https://github.com/microsoft/qdk-ec.git
    REF 3ff00c7d6200a652523791a8945cd47e16fb9050)

# Build qodec in its own workspace so unrelated qdk-ec crates do not affect
# dependency resolution, and so the repository's development Cargo settings
# do not apply to a cacheable library.
file(REMOVE_RECURSE "${SOURCE_PATH}/.cargo")
file(READ "${SOURCE_PATH}/qodec/Cargo.toml" qodec_manifest)
if(NOT qodec_manifest MATCHES "\n\\[workspace\\]")
    file(APPEND "${SOURCE_PATH}/qodec/Cargo.toml" [=[

[workspace]
members = ["bindings/c"]
resolver = "2"

[profile.release]
lto = true
codegen-units = 1
]=])
endif()
configure_file("${CMAKE_CURRENT_LIST_DIR}/Cargo.lock"
    "${SOURCE_PATH}/qodec/Cargo.lock" COPYONLY)

# Triplet variables let consumers select a specific Rust toolchain, Cargo
# configuration (for example, a registry mirror), and Rust flags. Because they
# live in the triplet, they are part of vcpkg's package ABI hash.
#   QODEC_CARGO         Path to the cargo executable.
#   QODEC_RUSTC         Path to the rustc executable; defaults to the rustc next
#                       to QODEC_CARGO when present.
#   QODEC_CARGO_CONFIG  List of Cargo config files or key=value overrides.
#   QODEC_RUSTFLAGS     Rust flags; defaults to a portable x86-64 baseline.
if(QODEC_CARGO)
    set(CARGO "${QODEC_CARGO}")
else()
    # vcpkg replaces PATH on Windows, dropping rustup's default bin directory.
    find_program(CARGO cargo PATHS "$ENV{USERPROFILE}/.cargo/bin" REQUIRED)
endif()
if(QODEC_RUSTC)
    set(ENV{RUSTC} "${QODEC_RUSTC}")
elseif(QODEC_CARGO)
    get_filename_component(cargo_dir "${QODEC_CARGO}" DIRECTORY)
    if(EXISTS "${cargo_dir}/rustc${VCPKG_HOST_EXECUTABLE_SUFFIX}")
        set(ENV{RUSTC} "${cargo_dir}/rustc${VCPKG_HOST_EXECUTABLE_SUFFIX}")
    endif()
endif()
set(cargo_config_args "")
foreach(config IN LISTS QODEC_CARGO_CONFIG)
    list(APPEND cargo_config_args --config "${config}")
endforeach()
if(NOT DEFINED QODEC_RUSTFLAGS)
    set(QODEC_RUSTFLAGS "-Ctarget-cpu=x86-64")
endif()

set(ENV{CARGO_TARGET_DIR} "${CURRENT_BUILDTREES_DIR}/cargo")
set(ENV{CARGO_PROFILE_RELEASE_DEBUG} false)
set(ENV{RUSTFLAGS} "${QODEC_RUSTFLAGS}")
vcpkg_execute_required_process(
    COMMAND "${CARGO}" ${cargo_config_args} rustc
        --locked --manifest-path "${SOURCE_PATH}/qodec/bindings/c/Cargo.toml"
        --release --lib -- --crate-type staticlib
    WORKING_DIRECTORY "${SOURCE_PATH}/qodec"
    LOGNAME cargo-${TARGET_TRIPLET}
)

file(INSTALL "${SOURCE_PATH}/qodec/bindings/c/include/qodec.h"
    DESTINATION "${CURRENT_PACKAGES_DIR}/include")
file(INSTALL
    "${CURRENT_BUILDTREES_DIR}/cargo/release/${VCPKG_TARGET_STATIC_LIBRARY_PREFIX}qodec_c${VCPKG_TARGET_STATIC_LIBRARY_SUFFIX}"
    DESTINATION "${CURRENT_PACKAGES_DIR}/lib")
file(INSTALL "${CMAKE_CURRENT_LIST_DIR}/qodecConfig.cmake"
    DESTINATION "${CURRENT_PACKAGES_DIR}/share/qodec")
file(INSTALL "${CMAKE_CURRENT_LIST_DIR}/usage"
    DESTINATION "${CURRENT_PACKAGES_DIR}/share/${PORT}")
vcpkg_install_copyright(FILE_LIST "${SOURCE_PATH}/qodec/LICENSE")
