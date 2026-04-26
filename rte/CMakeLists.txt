add_library(rte)

target_compile_features(rte PRIVATE cxx_std_26)

file(GLOB_RECURSE SOURCES CONFIGURE_DEPENDS src/*.cpp)
file(GLOB_RECURSE MODULES CONFIGURE_DEPENDS src/*.mpp)
target_sources(rte
    PRIVATE
        ${SOURCES}
    PUBLIC
        FILE_SET CXX_MODULES
        FILES ${MODULES}
)
