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


# Multi-cell 5G-LENA connectivity test
# 1 MBS + 7 SBSs + 140 UEs
build_exec(
    EXECNAME test-nr-multi-cell
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/test-nr-multi-cell.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)

# 5G-LENA downlink SINR measurement test
# Separate from the original multi-cell connectivity test
build_exec(
    EXECNAME test-nr-sinr
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/test-nr-sinr.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)

build_exec(
    EXECNAME test-nr-140ues
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/test-nr-140ues.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)

# ASM + 5G-LENA integration experiment
# 1 MBS + 7 SBSs + 140 UEs
# Separate from the verified 140-UE NR baseline
build_exec(
    EXECNAME test-nr-asm-integration
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/test-nr-asm-integration.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)


