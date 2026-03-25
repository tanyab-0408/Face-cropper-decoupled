cmake_minimum_required(VERSION 3.15)
project(FaceDetectionProcessor)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
find_package(OpenCV REQUIRED)
find_package(CUDA   REQUIRED)

# RabbitMQ-C (extractor only)
if(NOT DEFINED RABBITMQ_LIBRARY)
    find_package(rabbitmq-c CONFIG QUIET)
endif()
if(NOT rabbitmq-c_FOUND AND NOT DEFINED RABBITMQ_LIBRARY)
    set(RABBITMQ_INCLUDE_DIR "C:/rabbitmq-c/include"       CACHE PATH     "RabbitMQ-C include dir")
    set(RABBITMQ_LIBRARY     "C:/rabbitmq-c/lib/rabbitmq.lib" CACHE FILEPATH "RabbitMQ-C lib")
    if(EXISTS ${RABBITMQ_INCLUDE_DIR} AND EXISTS ${RABBITMQ_LIBRARY})
        add_library(rabbitmq::rabbitmq UNKNOWN IMPORTED)
        set_target_properties(rabbitmq::rabbitmq PROPERTIES
            IMPORTED_LOCATION          "${RABBITMQ_LIBRARY}"
            INTERFACE_INCLUDE_DIRECTORIES "${RABBITMQ_INCLUDE_DIR}"
        )
    else()
        message(FATAL_ERROR "RabbitMQ-C not found. Set RABBITMQ_INCLUDE_DIR / RABBITMQ_LIBRARY.")
    endif()
elseif(DEFINED RABBITMQ_LIBRARY)
    add_library(rabbitmq::rabbitmq UNKNOWN IMPORTED)
    set_target_properties(rabbitmq::rabbitmq PROPERTIES
        IMPORTED_LOCATION          "${RABBITMQ_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${RABBITMQ_INCLUDE_DIR}"
    )
endif()

# TensorRT (detector only)
set(TensorRT_ROOT "C:/Program Files/TensorRT_10_15_1_29" CACHE PATH "TensorRT root")

find_path(TensorRT_INCLUDE_DIR
    NAMES NvInfer.h
    PATHS ${TensorRT_ROOT}/include
    NO_DEFAULT_PATH
)
find_library(TensorRT_LIBRARY
    NAMES nvinfer_10.lib nvinfer
    PATHS ${TensorRT_ROOT}/lib
    NO_DEFAULT_PATH
)
find_library(TensorRT_ONNX_LIBRARY
    NAMES nvonnxparser_10.lib nvonnxparser
    PATHS ${TensorRT_ROOT}/lib
    NO_DEFAULT_PATH
)

if(NOT TensorRT_INCLUDE_DIR OR NOT TensorRT_LIBRARY)
    message(FATAL_ERROR "TensorRT not found. Set TensorRT_ROOT.")
endif()
message(STATUS "TensorRT lib  : ${TensorRT_LIBRARY}")
message(STATUS "TensorRT ONNX : ${TensorRT_ONNX_LIBRARY}")

# ---------------------------------------------------------------------------
# Common include dirs (both targets)
# ---------------------------------------------------------------------------
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/src
)

# ---------------------------------------------------------------------------
# extractor_app  — no CUDA / TRT
# ---------------------------------------------------------------------------
set(EXTRACTOR_SOURCES
    src/main_extractor.cpp
    src/utils/Config.cpp
    src/utils/Logger.cpp
    src/utils/FilePathParser.cpp
    src/rabbitmq/RabbitMQClient.cpp
    src/processor/FrameWriter.cpp
)
add_executable(extractor_app ${EXTRACTOR_SOURCES})
target_link_libraries(extractor_app
    ${OpenCV_LIBS}
    rabbitmq::rabbitmq
    ws2_32
    wsock32
)

# ---------------------------------------------------------------------------
# detector_app  — TRT + CUDA, no RabbitMQ
# ---------------------------------------------------------------------------
set(DETECTOR_SOURCES
    src/main_detector.cpp
    src/utils/Config.cpp
    src/utils/Logger.cpp
    src/processor/FrameReader.cpp
    src/processor/VideoProcessorTrt.cpp
)
add_executable(detector_app ${DETECTOR_SOURCES})
target_include_directories(detector_app PRIVATE
    ${TensorRT_INCLUDE_DIR}
    ${CUDA_INCLUDE_DIRS}
)
target_link_libraries(detector_app
    ${OpenCV_LIBS}
    ${CUDA_LIBRARIES}
    ${TensorRT_LIBRARY}
    ${TensorRT_ONNX_LIBRARY}
    ws2_32
    wsock32
)

# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
message(STATUS "OpenCV version : ${OpenCV_VERSION}")
message(STATUS "CUDA version   : ${CUDA_VERSION}")
