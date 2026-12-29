cmake_minimum_required(VERSION 3.22)
set(CMAKE_OSX_ARCHITECTURES "arm64;x86_64")
set(CMAKE_OSX_DEPLOYMENT_TARGET "10.13")
project(QVoxFX VERSION 0.1.0)
set(CMAKE_CXX_STANDARD 17)
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.4)
FetchContent_MakeAvailable(JUCE)
juce_add_plugin(QVoxFX
  PRODUCT_NAME "QVoxFX"
  PLUGIN_MANUFACTURER_CODE Qvox
  PLUGIN_CODE Qvfx
  FORMATS VST3 AU Standalone
  VST3_CATEGORIES Fx)
target_sources(QVoxFX PRIVATE Source/Plugin.cpp)
target_compile_definitions(QVoxFX PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(QVoxFX PRIVATE juce::juce_audio_utils juce::juce_dsp PUBLIC juce::juce_recommended_config_flags)
