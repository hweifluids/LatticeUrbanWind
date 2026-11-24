if(NOT DEFINED TARGET_EXE OR NOT DEFINED SEARCH_DIR OR NOT DEFINED DEST_DIR)
    message(FATAL_ERROR "DeployHdf5RuntimeDlls.cmake requires TARGET_EXE, SEARCH_DIR, and DEST_DIR")
endif()

file(GET_RUNTIME_DEPENDENCIES
    EXECUTABLES "${TARGET_EXE}"
    DIRECTORIES "${SEARCH_DIR}"
    RESOLVED_DEPENDENCIES_VAR _resolved_dlls
    UNRESOLVED_DEPENDENCIES_VAR _unresolved_dlls
    PRE_EXCLUDE_REGEXES "api-ms-.*" "ext-ms-.*" "nvrtc.*\\.dll" "nvcuda\\.dll" "msmpi\\.dll"
    POST_EXCLUDE_REGEXES ".*[Ss][Yy][Ss][Tt][Ee][Mm]32/.*\\.dll")

file(TO_CMAKE_PATH "${SEARCH_DIR}" _search_dir_norm)
string(TOLOWER "${_search_dir_norm}" _search_lower)

foreach(_dll IN LISTS _resolved_dlls)
    file(TO_CMAKE_PATH "${_dll}" _dll_norm)
    string(TOLOWER "${_dll_norm}" _dll_lower)
    string(FIND "${_dll_lower}" "${_search_lower}" _match_pos)
    if(_match_pos EQUAL 0)
        get_filename_component(_dll_name "${_dll_norm}" NAME)
        file(COPY_FILE "${_dll_norm}" "${DEST_DIR}/${_dll_name}" ONLY_IF_DIFFERENT)
    endif()
endforeach()
