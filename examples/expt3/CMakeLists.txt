add_executable(expt3)

target_compile_features(expt3 PRIVATE cxx_std_26)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS src/*.cpp)
file(GLOB_RECURSE MODULES CONFIGURE_DEPENDS src/*.mpp)
target_sources(expt3
    PRIVATE
        ${SOURCES}
    PRIVATE
        FILE_SET CXX_MODULES
        FILES ${MODULES}
)

target_link_libraries(expt3 PRIVATE rte)
