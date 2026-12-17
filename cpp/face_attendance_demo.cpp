#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>

// Minimal high-performance C++ demo using OpenCV YuNet + SFace.
// This demonstrates the real-time pipeline in native C++ for the performance priority.
// Build: see cpp/CMakeLists.txt

static double cosine_score(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat na, nb;
    cv::normalize(a, na);
    cv::normalize(b, nb);
    return na.dot(nb);
}

int main(int argc, char** argv) {
    std::string detModel = (argc > 1) ? argv[1] : "models/face_detection_yunet_2023mar.onnx";
    std::string recModel = (argc > 2) ? argv[2] : "models/face_recognition_sface_2021dec.onnx";
    int camIndex = (argc > 3) ? std::atoi(argv[3]) : 0;

    cv::Ptr<cv::FaceDetectorYN> detector = cv::FaceDetectorYN::create(
        detModel, "", cv::Size(320, 320), 0.75f, 0.3f, 5000);
    cv::Ptr<cv::FaceRecognizerSF> recognizer = cv::FaceRecognizerSF::create(recModel, "");

    cv::VideoCapture cap(camIndex);
    if (!cap.isOpened()) {
        std::cerr << "Cannot open camera " << camIndex << std::endl;
        return 1;
    }
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    std::cout << "FaceAttendance C++ demo running. Press 'q' to quit." << std::endl;
    cv::Mat frame;
    double fps = 0.0;
    int frames = 0;
    int64 t0 = cv::getTickCount();

    while (true) {
        if (!cap.read(frame) || frame.empty()) break;
        detector->setInputSize(frame.size());

        cv::Mat faces;
        detector->detect(frame, faces);

        for (int i = 0; i < faces.rows; ++i) {
            cv::Mat faceRow = faces.row(i);
            int x = static_cast<int>(faceRow.at<float>(0, 0));
            int y = static_cast<int>(faceRow.at<float>(0, 1));
            int w = static_cast<int>(faceRow.at<float>(0, 2));
            int h = static_cast<int>(faceRow.at<float>(0, 3));
            float score = faceRow.at<float>(0, 14);

            cv::Mat aligned, feat;
            recognizer->alignCrop(frame, faceRow, aligned);
            recognizer->feature(aligned, feat);
            feat = feat.clone();

            cv::rectangle(frame, cv::Rect(x, y, w, h), cv::Scalar(0, 200, 0), 2);
            char label[128];
            std::snprintf(label, sizeof(label), "face %.2f", score);
            cv::putText(frame, label, cv::Point(x, std::max(20, y - 10)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 200, 0), 2);
            // In a full implementation, compare feat against enrolled embeddings here.
        }

        frames++;
        int64 t1 = cv::getTickCount();
        double elapsed = (t1 - t0) / cv::getTickFrequency();
        if (elapsed >= 1.0) {
            fps = frames / elapsed;
            frames = 0;
            t0 = t1;
        }
        char perf[128];
        std::snprintf(perf, sizeof(perf), "FPS: %.1f  Faces: %d", fps, faces.rows);
        cv::putText(frame, perf, cv::Point(10, 30), cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 255), 2);

        cv::imshow("FaceAttendance C++ Demo", frame);
        int key = cv::waitKey(1);
        if (key == 'q' || key == 27) break;
    }
    return 0;
}
