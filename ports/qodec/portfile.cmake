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
    REF d2abd04962ff514242f5e7effcd22e444d77e307)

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
else()
    unset(ENV{RUSTC})
endif()
set(cargo_config_args "")
foreach(config IN LISTS QODEC_CARGO_CONFIG)
    list(APPEND cargo_config_args --config "${config}")
endforeach()
if(DEFINED QODEC_RUSTFLAGS)
    set(ENV{RUSTFLAGS} "${QODEC_RUSTFLAGS}")
else()
    unset(ENV{RUSTFLAGS})
endif()

set(ENV{CARGO_TARGET_DIR} "${CURRENT_BUILDTREES_DIR}/cargo")
set(ENV{CARGO_PROFILE_RELEASE_DEBUG} false)
vcpkg_execute_required_process(
    COMMAND "${CARGO}" ${cargo_config_args} rustc
        --locked --manifest-path "${SOURCE_PATH}/qodec/bindings/c/Cargo.toml"
        --release --lib -- --crate-type staticlib
    WORKING_DIRECTORY "${CURRENT_BUILDTREES_DIR}"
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
