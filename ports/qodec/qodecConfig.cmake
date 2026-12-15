get_filename_component(_qodec_prefix "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)

if(NOT TARGET qodec::qodec)
    add_library(qodec::qodec STATIC IMPORTED)
    set_target_properties(qodec::qodec PROPERTIES
        IMPORTED_LOCATION
            "${_qodec_prefix}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}qodec_c${CMAKE_STATIC_LIBRARY_SUFFIX}"
        INTERFACE_INCLUDE_DIRECTORIES "${_qodec_prefix}/include")
    target_link_libraries(qodec::qodec INTERFACE
        "$<$<PLATFORM_ID:Windows>:kernel32;ntdll;userenv;ws2_32;dbghelp;synchronization>"
        "$<$<PLATFORM_ID:Darwin>:System>"
        "$<$<PLATFORM_ID:Linux>:gcc_s;util;rt;pthread;m;dl>")
endif()

unset(_qodec_prefix)
