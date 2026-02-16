#include "face_recognizer.h"
#include <fstream>
#include <sstream>
#include <cmath>
#include <numeric> 
#include <algorithm>
#include <glib.h>

FaceDatabase::FaceDatabase() {
    g_print("Initializing Face Database...\n");
    match_threshold_ = 0.4f; 
}

FaceDatabase::~FaceDatabase() {
    g_print("Shutting down Face Database...\n");
}

// Normalizing vectors in place
static void normalize_vector(std::vector<float>& vec) {
    float sum = 0.0f;
    for (float val : vec) sum += val * val;
    float norm = std::sqrt(sum);
    
    if (norm > 1e-6) { 
        for (float& val : vec) val /= norm;
    }
}


bool FaceDatabase::exists(const std::string& name) {
    std::lock_guard<std::mutex> lock(db_mutex_);
    return known_faces_map.find(name) != known_faces_map.end();
}


void FaceDatabase::add_face(const std::string& name, const std::vector<float>& embedding) {
    std::lock_guard<std::mutex> lock(db_mutex_);
    
    FaceEmbedding face;
    face.name = name;
    face.embedding = embedding;

    // Normalize BEFORE storing in either container
    normalize_vector(face.embedding);
    
    // 1. Add to Vector (for matching)
    known_faces_.push_back(face);

    // 2. Add to Map (for existence checking)
    known_faces_map[name] = face.embedding;

    g_print("Added new face to database: %s\n", name.c_str());
}

bool FaceDatabase::load_from_file(const std::string& filepath) {
    std::lock_guard<std::mutex> lock(db_mutex_);
    
    std::ifstream file(filepath);
    if (!file.is_open()) {
        g_printerr("Failed to open face database: %s\n", filepath.c_str());
        return false;
    }
    
    // Clear BOTH containers
    known_faces_.clear();
    known_faces_map.clear();

    std::string line;
    
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') continue;
        
        std::istringstream iss(line);
        std::string name;
        
        if (!(iss >> name)) continue;
        
        std::vector<float> embedding;
        float value;
        while (iss >> value) {
            embedding.push_back(value);
        }
        
        if (!embedding.empty()) {
            normalize_vector(embedding);

            // 1. Push to Vector
            FaceEmbedding face;
            face.name = name;
            face.embedding = embedding;
            known_faces_.push_back(face);

            // 2. Insert into Map
            known_faces_map[name] = embedding;
            
            if (embedding.size() != 512) {
                g_print("WARNING: Face %s has unusual embedding size: %lu\n", name.c_str(), embedding.size());
            }
        }
    }
    
    file.close();
    g_print("Face database loaded: %zu faces\n", known_faces_.size());
    return !known_faces_.empty();
}

float FaceDatabase::cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return -1.0f;
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
}

std::string FaceDatabase::match_face(const std::vector<float>& query_embedding, float* confidence) {
    std::lock_guard<std::mutex> lock(db_mutex_);
    
    if (known_faces_.empty()) {
        if (confidence) *confidence = 0.0f;
        return "Unknown";
    }
    
    float best_similarity = -1.0f;
    std::string best_match = "Unknown";
    
    // We still iterate the VECTOR here because we need to compare against ALL faces
    for (const auto& face : known_faces_) {
        float similarity = cosine_similarity(query_embedding, face.embedding);
        
        if (similarity > best_similarity) {
            best_similarity = similarity;
            best_match = face.name;
        }
    }
    
    if (confidence) {
        *confidence = best_similarity;
    }
    
    if (best_similarity < match_threshold_) {
        return "Unknown";
    }
    
    return best_match;
}

size_t FaceDatabase::get_face_count() const {
    return known_faces_.size();
}

FaceDatabase* get_face_database() {
    static FaceDatabase instance;
    return &instance;
}

