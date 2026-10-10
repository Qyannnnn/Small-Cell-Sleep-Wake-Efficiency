# FYP Gym Bridge - standalone environment verification test

build_exec(
    EXECNAME test-asm-env-v2-bridge
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/test-asm-env-v2.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)

# 5G-LENA connectivity test (1 gNB + 1 UE)
build_exec(
    EXECNAME test-nr-connectivity
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/test-nr-connectivity.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)

