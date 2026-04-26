add_executable(expt1)

target_compile_features(expt1 PRIVATE cxx_std_26)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS src/*.cpp)
file(GLOB_RECURSE MODULES CONFIGURE_DEPENDS src/*.mpp)
target_sources(expt1
    PRIVATE
        ${SOURCES}
    PRIVATE
        FILE_SET CXX_MODULES
        FILES ${MODULES}
)

target_link_libraries(expt1 PRIVATE rte)
