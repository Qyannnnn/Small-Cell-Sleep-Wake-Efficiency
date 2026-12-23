# The simulator of the final runs: one MBS, five SBSs and 50 users in 5G-LENA, controlled step by step by the
# Python agents (dfdrl/) over a stdin/stdout pipe.
include_directories("${CMAKE_CURRENT_SOURCE_DIR}")

build_exec(EXECNAME fyp-nr-train EXECNAME_PREFIX scratch_fyp-gym-bridge_
 SOURCE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/fyp-nr-train.cc"
 LIBRARIES_TO_LINK "${ns3-libs}" "${ns3-contrib-libs}"
 EXECUTABLE_DIRECTORY_PATH "${CMAKE_OUTPUT_DIRECTORY}/scratch/fyp-gym-bridge/")
