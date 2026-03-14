#ifndef FACE_RECOGNIZER_H
#define FACE_RECOGNIZER_H

#include <string>
#include <vector>
#include <map>
#include <mutex>


struct FaceEmbedding {
    std::vector<float> embedding;
    std::string name;
    // int embedding_size;
};


class FaceDatabase {
public:
    FaceDatabase();
    ~FaceDatabase();
    
    bool load_from_file(const std::string& filepath);
    void add_face(const std::string& name, const std::vector<float>& embedding);
    std::string match_face(const std::vector<float>& query_embedding, float* confidence);
    size_t get_face_count() const;

    // Check if name exists
    bool exists(const std::string& name);
    
private:
    std::vector<FaceEmbedding> known_faces_;
    std::map<std::string, std::vector<float>> known_faces_map;
    std::mutex db_mutex_;
    float cosine_similarity(const std::vector<float>& a, const std::vector<float>& b);
    float match_threshold_ = 0.2f; //! can modify this threshold based on testing
};

FaceDatabase* get_face_database();

#endif