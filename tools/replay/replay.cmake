# Adds the CPU replay harness to a Seppia source tree without editing its CMakeLists.txt.
# Used as -DCMAKE_PROJECT_seppia_INCLUDE=<this file>. See build.sh.
set(REPLAY_DIR ${CMAKE_CURRENT_LIST_DIR})
function(add_replay)
  file(STRINGS ${PROJECT_SOURCE_DIR}/src/text/chat.h stats REGEX "set_prompt_stats")
  file(STRINGS ${PROJECT_SOURCE_DIR}/src/text/tokenizer.h fast REGEX "set_fast_encode")
  add_executable(replay ${REPLAY_DIR}/replay.cpp)
  target_link_libraries(replay PRIVATE seppia_serve seppia_text seppia_model_qwen4_host nlohmann_json::nlohmann_json)
  target_compile_definitions(replay PRIVATE
    REPLAY_STATS=$<BOOL:${stats}> REPLAY_FAST=$<BOOL:${fast}>)
  target_compile_options(replay PRIVATE -Wall -Wextra)
endfunction()
cmake_language(DEFER CALL add_replay)
