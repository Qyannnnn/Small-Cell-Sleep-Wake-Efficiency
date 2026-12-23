# Make FYP headers accessible to test programs
include_directories("${CMAKE_CURRENT_SOURCE_DIR}")

# FYP Gym Bridge - standalone environment verification test


if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-asm-env-v2.cc")
build_exec(
    EXECNAME test-asm-env-v2-bridge
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-asm-env-v2.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)
endif()

# 5G-LENA connectivity test (1 gNB + 1 UE)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-connectivity.cc")
build_exec(
    EXECNAME test-nr-connectivity
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-connectivity.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)
endif()


# Multi-cell 5G-LENA connectivity test
# 1 MBS + 7 SBSs + 140 UEs
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-multi-cell.cc")
build_exec(
    EXECNAME test-nr-multi-cell
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-multi-cell.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)
endif()

# 5G-LENA downlink SINR measurement test
# Separate from the original multi-cell connectivity test
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-sinr.cc")
build_exec(
    EXECNAME test-nr-sinr
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-sinr.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-140ues.cc")
build_exec(
    EXECNAME test-nr-140ues
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-140ues.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)
endif()

# ASM + 5G-LENA integration experiment
# 1 MBS + 7 SBSs + 140 UEs
# Separate from the verified 140-UE NR baseline
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-asm-integration.cc")
build_exec(
    EXECNAME test-nr-asm-integration
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-asm-integration.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)
endif()

# 5G-LENA runtime SBS radio-power control experiment
# 1 MBS + 7 SBSs + 140 UEs
# Separate from the original ASM integration test
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-radio-control.cc")
build_exec(
    EXECNAME test-nr-radio-control
    EXECNAME_PREFIX scratch_fyp-gym-bridge_
    SOURCE_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-nr-radio-control.cc"
    LIBRARIES_TO_LINK
        "${ns3-libs}"
        "${ns3-contrib-libs}"
    EXECUTABLE_DIRECTORY_PATH
        "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)
endif()



if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-gym-bridge.cc")
build_exec(
 EXECNAME test-gym-bridge
 EXECNAME_PREFIX scratch_fyp-gym-bridge_
 SOURCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-gym-bridge.cc" "${CMAKE_CURRENT_SOURCE_DIR}/asm-gym-env.cc"
 LIBRARIES_TO_LINK "${ns3-libs}" "${ns3-contrib-libs}"
 EXECUTABLE_DIRECTORY_PATH "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/"
)
endif()

build_exec(EXECNAME fyp-logical-train EXECNAME_PREFIX scratch_fyp-gym-bridge_
 SOURCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/fyp-logical-train.cc"
 LIBRARIES_TO_LINK "${ns3-libs}" "${ns3-contrib-libs}"
 EXECUTABLE_DIRECTORY_PATH "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/")

build_exec(EXECNAME fyp-nr-train EXECNAME_PREFIX scratch_fyp-gym-bridge_
 SOURCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/fyp-nr-train.cc"
 LIBRARIES_TO_LINK "${ns3-libs}" "${ns3-contrib-libs}"
 EXECUTABLE_DIRECTORY_PATH "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/")

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-methodology-environment.cc")
build_exec(EXECNAME test-methodology-environment EXECNAME_PREFIX scratch_fyp-gym-bridge_
 SOURCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/tests/test-methodology-environment.cc"
 LIBRARIES_TO_LINK "${ns3-libs}" "${ns3-contrib-libs}"
 EXECUTABLE_DIRECTORY_PATH "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/")
endif()
