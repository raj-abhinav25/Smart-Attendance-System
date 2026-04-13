#include <opencv2/opencv.hpp>
#include <opencv2/objdetect.hpp>
#include <iostream>
#include <fstream>
#include <ctime>
#include <vector>
#include <string>
#include <map>
#include <chrono>
#include <algorithm>

using namespace std;
using namespace cv;

// Helper to get current date/time as a string
string currentDateTime() {
    time_t     now = time(0);
    struct tm  tstruct;
    char       buf[80];
#ifdef _MSC_VER
    localtime_s(&tstruct, &now);
#else
    tstruct = *localtime(&now);
#endif
    strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tstruct);
    return buf;
}

// Structure to hold a registered person's feature and name
struct RegisteredPerson {
    string name;
    Mat feature;
};

vector<RegisteredPerson> registeredFaces;
map<string, time_t> lastLoggedTimes;
const int COOLDOWN_SECONDS = 300; // 5 minutes cooldown before logging the same person again

void loadRegisteredFaces(const string& filename) {
    FileStorage fs(filename, FileStorage::READ);
    if (!fs.isOpened()) {
        cout << "No registered faces found (" << filename << "). Start fresh!" << endl;
        return;
    }
    
    FileNode root = fs.root();
    for (FileNodeIterator it = root.begin(); it != root.end(); ++it) {
        RegisteredPerson person;
        person.name = (*it).name(); // The node name is the person's name
        (*it) >> person.feature;
        registeredFaces.push_back(person);
    }
    fs.release();
    cout << "Loaded " << registeredFaces.size() << " registered face(s)." << endl;
}

void saveRegisteredFace(const string& filename, const string& name, const Mat& feature) {
    FileStorage fs(filename, FileStorage::APPEND);
    if (!fs.isOpened()) {
        // If it doesn't exist, create it
        fs.open(filename, FileStorage::WRITE);
    }
    // Write the feature with the name as the key
    fs << name << feature;
    fs.release();
}

void logAttendance(const string& name) {
    time_t now = time(0);
    if (lastLoggedTimes.find(name) != lastLoggedTimes.end()) {
        if (difftime(now, lastLoggedTimes[name]) < COOLDOWN_SECONDS) {
            return; // Too soon to log again
        }
    }
    
    lastLoggedTimes[name] = now;
    ofstream file("attendance.csv", ios_base::app);
    if (file.is_open()) {
        file << name << "," << currentDateTime() << "\n";
        file.close();
        cout << ">>> Logged attendance for " << name << " at " << currentDateTime() << endl;
    } else {
        cerr << "Error: Could not open attendance.csv!" << endl;
    }
}

int main(int argc, char** argv) {
    // 1. Initialize DNN-based Face Detector (YuNet) and Recognizer (SFace)
    string detectorModel = "face_detection_yunet_2023mar.onnx";
    string recognizerModel = "face_recognition_sface_2021dec.onnx";
    
    // Pointers for our detector and recognizer
    Ptr<FaceDetectorYN> faceDetector;
    Ptr<FaceRecognizerSF> faceRecognizer;

    try {
        faceRecognizer = FaceRecognizerSF::create(recognizerModel, "");
    } catch (const Exception& e) {
        cerr << "Error loading SFace model: " << e.what() << endl;
        cerr << "Make sure " << recognizerModel << " is in the same directory." << endl;
        return -1;
    }
    
    // 2. Load already registered faces
    loadRegisteredFaces("registered_faces.yml");

    // 3. Open webcam or specific camera source
    VideoCapture cap;
    if (argc > 1) {
        string source = argv[1];
        if (source.length() == 1 && isdigit(source[0])) {
            int camIdx = stoi(source);
            // Force DirectShow to prevent MSMF black screen bug on Windows
            cap.open(camIdx, CAP_DSHOW); 
            if (!cap.isOpened()) cap.open(camIdx); // fallback
        } else {
            cap.open(source); // IP stream
            // Give IP cameras a bit more time
            waitKey(1000);
        }
    } else {
        cap.open(0, CAP_DSHOW); // Default webcam
        if (!cap.isOpened()) cap.open(0);
    }

    if (!cap.isOpened()) {
        cerr << "Error: Could not open the webcam/stream!" << endl;
        return -1;
    }

    // Force resolution request: this often wakes up cameras sending black frames!
    cap.set(CAP_PROP_FRAME_WIDTH, 640);
    cap.set(CAP_PROP_FRAME_HEIGHT, 480);
    
    cout << "Camera backend in use: " << cap.getBackendName() << endl;

    Mat frame;
    // Retry reading the first frame up to 30 times (helps with IP cameras)
    for (int i = 0; i < 30; i++) {
        cap.read(frame);
        if (!frame.empty()) {
            Mat gray;
            cvtColor(frame, gray, COLOR_BGR2GRAY);
            if (countNonZero(gray) > 0) {
                break; // We got a non-black frame!
            }
        }
        waitKey(100);
    }
    
    if (frame.empty()) {
        cerr << "Error: Webcam returned empty frames. The stream might be unreachable or sending black data." << endl;
        return -1;
    }

    // Initialize YuNet Face Detector with the camera's input size
    try {
        // Lowered scoreThreshold to 0.45, and increased NMS to 0.5 (to allow partially overlapping faces of people standing close)
        faceDetector = FaceDetectorYN::create(detectorModel, "", frame.size(), 0.45f, 0.5f, 5000);
    } catch (const Exception& e) {
        cerr << "Error loading YuNet model: " << e.what() << endl;
        cerr << "Make sure " << detectorModel << " is in the same directory." << endl;
        return -1;
    }

    cout << "\n==========================================" << endl;
    cout << " SMART ATTENDANCE SYSTEM " << endl;
    cout << "==========================================" << endl;
    cout << "Controls:" << endl;
    cout << "   [R] - Register a new person's face" << endl;
    cout << "   [ESC] or [Q] - Quit" << endl;
    cout << "==========================================\n" << endl;

    // Create CSV header if it doesn't exist
    ifstream checkFile("attendance.csv");
    if (!checkFile.good()) {
        ofstream out("attendance.csv");
        out << "Name,Timestamp\n";
        out.close();
    }
    checkFile.close();

    bool isRegistering = false;

    while (true) {
        cap.read(frame);
        if (frame.empty()) break;

        // Detect faces: output is a Mat containing rows (one for each face)
        Mat faces;
        faceDetector->setInputSize(frame.size());
        faceDetector->detect(frame, faces);

        int numFaces = faces.empty() ? 0 : faces.rows;
        putText(frame, "Faces Detected: " + to_string(numFaces), Point(10, 30), FONT_HERSHEY_SIMPLEX, 0.8, Scalar(255, 0, 0), 2);

        // Process each detected face
        if (!faces.empty()) {
            for (int i = 0; i < faces.rows; i++) {
                // Get face bounding box and draw it
                Rect box = Rect(int(faces.at<float>(i, 0)), int(faces.at<float>(i, 1)), 
                                int(faces.at<float>(i, 2)), int(faces.at<float>(i, 3)));
                
                // Align face and extract features
                Mat alignedFace, feature;
                bool extracted = false;
                try {
                    faceRecognizer->alignCrop(frame, faces.row(i), alignedFace);
                    faceRecognizer->feature(alignedFace, feature);
                    extracted = true;
                } catch(...) { } // If extraction fails, we still draw the bounding box

                string labelText = "Unknown";
                Scalar color = Scalar(0, 0, 255); // Red for unknown

                // Recognize logic (compare with registered faces)
                if (extracted && !registeredFaces.empty()) {
                    double maxCosine = 0.0;
                    string bestMatch = "";
                    
                    for (const auto& person : registeredFaces) {
                        double cosine = faceRecognizer->match(feature, person.feature, FaceRecognizerSF::DisType::FR_COSINE);
                        if (cosine > maxCosine) {
                            maxCosine = cosine;
                            bestMatch = person.name;
                        }
                    }

                    // SFace recommend cosine threshold > 0.363 for same person
                    if (maxCosine >= 0.363) {
                        labelText = bestMatch + " (" + to_string((int)(maxCosine * 100)) + "%)";
                        color = Scalar(0, 255, 0); // Green for recognized
                        
                        // Log attendance
                        logAttendance(bestMatch);
                    }
                }

                // Handling Registration request for the BIGGEST face in frame
                // We only process registration for the first face (usually the one closest to camera)
                if (isRegistering && i == 0) {
                    cout << "\n>>> REGISTRATION MODE <<<" << endl;
                    cout << "Enter name for the detected face: ";
                    string name;
                    cin >> name;
                    
                    // Replace space or invalid XML chars with underscore
                    replace(name.begin(), name.end(), ' ', '_'); 

                    saveRegisteredFace("registered_faces.yml", name, feature);
                    
                    RegisteredPerson rp;
                    rp.name = name;
                    rp.feature = feature;
                    registeredFaces.push_back(rp);
                    
                    cout << ">>> Successfully registered: " << name << "!\n" << endl;
                    isRegistering = false;
                }

                // Draw bounding box
                rectangle(frame, box, color, 2);
                putText(frame, labelText, Point(box.x, box.y - 10), FONT_HERSHEY_SIMPLEX, 0.8, color, 2);
            }
        } else {
            if (isRegistering) {
                cout << "No face detected to register. Press R and try again." << endl;
                isRegistering = false;
            }
        }

        imshow("Smart Attendance System", frame);

        char key = (char)waitKey(30);
        if (key == 27 || key == 'q' || key == 'Q') {
            break;
        } else if (key == 'r' || key == 'R') {
            isRegistering = true; // Flag to trigger registration in the next frame
        }
    }

    cap.release();
    destroyAllWindows();
    return 0;
}
