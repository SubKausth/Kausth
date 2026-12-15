cmake_minimum_required(VERSION 3.22)
project(Kausth VERSION 1.0.0)
set(CMAKE_CXX_STANDARD 17)
include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.4 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(JUCE)
juce_add_plugin(Kausth PRODUCT_NAME "Kausth" COMPANY_NAME "Kausth" FORMATS VST3 Standalone
  IS_SYNTH TRUE NEEDS_MIDI_INPUT TRUE VST3_CATEGORIES Instrument Synth
  PLUGIN_MANUFACTURER_CODE Ksth PLUGIN_CODE Kau1)
juce_add_binary_data(KausthData SOURCES Source/logo.png Source/mascote.png Source/fogo.png)
target_sources(Kausth PRIVATE Source/Main.cpp)
target_compile_definitions(Kausth PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(Kausth PRIVATE KausthData juce::juce_audio_utils juce::juce_dsp PUBLIC juce::juce_recommended_config_flags)
