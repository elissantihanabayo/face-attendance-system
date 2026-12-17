cmake_minimum_required(VERSION 3.10)
project(FaceAttendanceDemo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)

add_executable(face_attendance_demo face_attendance_demo.cpp)
target_include_directories(face_attendance_demo PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(face_attendance_demo PRIVATE ${OpenCV_LIBS})

if (MSVC)
  target_compile_options(face_attendance_demo PRIVATE /W3)
else()
  target_compile_options(face_attendance_demo PRIVATE -Wall -Wextra -O2)
endif()
