add_executable(basic)

target_compile_features(basic PRIVATE cxx_std_26)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS src/*.cpp)
file(GLOB_RECURSE MODULES CONFIGURE_DEPENDS src/*.mpp)
target_sources(basic
    PRIVATE
        ${SOURCES}
    PRIVATE
        FILE_SET CXX_MODULES
        FILES ${MODULES}
)

target_link_libraries(basic PRIVATE rte)
