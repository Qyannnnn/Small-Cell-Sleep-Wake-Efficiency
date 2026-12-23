# Builds the network simulation (the environment): one MBS, five SBSs and 50 users in 5G-LENA, controlled step by
# step by the Python agents (dfdrl/) over a stdin/stdout pipe. Source files are in environment/.
include_directories("${CMAKE_CURRENT_SOURCE_DIR}/environment")

build_exec(EXECNAME network-simulation EXECNAME_PREFIX scratch_fyp-gym-bridge_
 SOURCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/environment/main.cc"
 LIBRARIES_TO_LINK "${ns3-libs}" "${ns3-contrib-libs}"
 EXECUTABLE_DIRECTORY_PATH "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/")
