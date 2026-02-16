#include <cassert>
#include <algorithm>
#include <iostream>
#include <cmath>

#include "nvdsinfer_custom_impl.h"

#define NMS_THRESH 0.45

extern "C" bool
NvDsInferParseYoloFace(std::vector<NvDsInferLayerInfo> const& outputLayersInfo, NvDsInferNetworkInfo const& networkInfo,
    NvDsInferParseDetectionParams const& detectionParams, std::vector<NvDsInferInstanceMaskInfo>& objectList);

static float
clamp(float val, float minVal, float maxVal)
{
  assert(minVal <= maxVal);
  return std::min(maxVal, std::max(minVal, val));
}

static float
overlap1D(float x1min, float x1max, float x2min, float x2max)
{
  if (x1min > x2min) {
    std::swap(x1min, x2min);
    std::swap(x1max, x2max);
  }
  return x1max < x2min ? 0 : std::min(x1max, x2max) - x2min;
}

static float
computeIoU(NvDsInferInstanceMaskInfo& bbox1, NvDsInferInstanceMaskInfo& bbox2)
{
  float overlapX = overlap1D(bbox1.left, bbox1.left + bbox1.width, bbox2.left, bbox2.left + bbox2.width);
  float overlapY = overlap1D(bbox1.top, bbox1.top + bbox1.height, bbox2.top, bbox2.top + bbox2.height);
  float area1 = (bbox1.width) * (bbox1.height);
  float area2 = (bbox2.width) * (bbox2.height);
  float overlap2D = overlapX * overlapY;
  float u = area1 + area2 - overlap2D;
  return u == 0 ? 0 : overlap2D / u;
}

static std::vector<NvDsInferInstanceMaskInfo>
nonMaximumSuppression(std::vector<NvDsInferInstanceMaskInfo> binfo)
{
  std::stable_sort(binfo.begin(), binfo.end(), [](const NvDsInferInstanceMaskInfo& b1,
      const NvDsInferInstanceMaskInfo& b2) {
    return b1.detectionConfidence > b2.detectionConfidence;
  });

  std::vector<NvDsInferInstanceMaskInfo> out;

  for (auto& i : binfo) {
    bool keep = true;
    for (auto& j : out) {
        float overlap = computeIoU(i, j);
        if (overlap > NMS_THRESH) {
            keep = false;
            break;
        }
    }
    if (keep) {
      out.push_back(i);
    }
    else {
      // Memory Management: We allocated 'mask' with new[], so we must delete it if we discard the box.
      if(i.mask) delete[] i.mask;
      i.mask = nullptr;
    }
  }

  return out;
}

static std::vector<NvDsInferInstanceMaskInfo>
nmsAllClasses(std::vector<NvDsInferInstanceMaskInfo>& binfo)
{
  return nonMaximumSuppression(binfo);
}

static void
addFaceProposal(const float* output, uint netW, uint netH, uint anchorIdx, uint numAnchors, NvDsInferInstanceMaskInfo& b)
{
  // Landmarks start at index 5 (0-3 box, 4 conf).
  // 5 landmarks * (x,y) = 10 values.
  // In 1x15x8400 layout, channel C at anchor A is at: output[C * numAnchors + A]
  
  size_t landmarksSize = 15; // 5 points * 3 (x,y,vis)
  b.mask = new float[landmarksSize];
  
  // Keypoint indices in YOLOv8 Face: 5,6 (eye), 7,8 (eye), 9,10 (nose)... 
  // There are 5 keypoints total.
  for (int k = 0; k < 5; ++k) {
      float kx = output[(5 + k * 2) * numAnchors + anchorIdx];
      float ky = output[(5 + k * 2 + 1) * numAnchors + anchorIdx];
      
      b.mask[k * 3 + 0] = clamp(kx, 0, netW);
      b.mask[k * 3 + 1] = clamp(ky, 0, netH);
      b.mask[k * 3 + 2] = 1.0f; // Visibility
  }

  b.mask_width = netW;
  b.mask_height = netH;
  b.mask_size = sizeof(float) * landmarksSize;
}

static std::vector<NvDsInferInstanceMaskInfo>
decodeTensorYoloFace(const float* output, uint numAnchors, uint numChannels, uint netW, uint netH,
    const std::vector<float>& preclusterThreshold)
{
  std::vector<NvDsInferInstanceMaskInfo> objects;

  // Loop over Anchors (usually 8400)
  for (uint n = 0; n < numAnchors; ++n) {
    
    // Transpose Logic
    // Tensor is [Channels, Anchors]. Access pattern: output[Channel * numAnchors + AnchorIndex]
    
    // Channel 4 is confidence
    float boxProb = output[4 * numAnchors + n];

    if (boxProb < preclusterThreshold[0]) {
      continue;
    }

    // Box Format Conversion (Center-WH -> Corner-XYXY)
    float cx = output[0 * numAnchors + n];
    float cy = output[1 * numAnchors + n];
    float w  = output[2 * numAnchors + n];
    float h  = output[3 * numAnchors + n];

    float x1 = cx - w / 2.0f;
    float y1 = cy - h / 2.0f;
    float x2 = cx + w / 2.0f;
    float y2 = cy + h / 2.0f;

    NvDsInferInstanceMaskInfo b;
    
    // Clamp coordinates
    b.left = clamp(x1, 0, netW);
    b.top = clamp(y1, 0, netH);
    b.width = clamp(x2 - b.left, 0, netW); 
    b.height = clamp(y2 - b.top, 0, netH);
    
    // Sanity check
    if (b.width < 1 || b.height < 1) continue;

    b.detectionConfidence = boxProb;
    b.classId = 0; // Face is class 0

    // Add landmarks
    addFaceProposal(output, netW, netH, n, numAnchors, b);

    objects.push_back(b);
  }

  return objects;
}

extern "C" bool
NvDsInferParseCustomYoloFace(std::vector<NvDsInferLayerInfo> const& outputLayersInfo,
    NvDsInferNetworkInfo const& networkInfo, NvDsInferParseDetectionParams const& detectionParams,
    std::vector<NvDsInferInstanceMaskInfo>& objectList)
{
  if (outputLayersInfo.empty()) {
    std::cerr << "ERROR - Could not find output layer" << std::endl;
    return false;
  }

  const NvDsInferLayerInfo& layer = outputLayersInfo[0];

  // YOLOv8 Output is [1, Channels, Anchors] 
  // e.g., [1, 15, 8400]
  // DeepStream sees dimensions in inferDims.d[]
  // Usually d[0] is Channels, d[1] is Anchors (if HW is flattened) or vice-versa depending on engine.
  // Standard PyTorch export results in d[0]=15, d[1]=8400 (or flattened buffer size).
  
  // We assume the smaller dimension is channels, larger is anchors.
  uint dim1 = layer.inferDims.d[0];
  uint dim2 = layer.inferDims.d[1];
  
  uint numChannels = (dim1 < dim2) ? dim1 : dim2;
  uint numAnchors = (dim1 < dim2) ? dim2 : dim1;
  
  // If dim1 was actually anchors (transposed model), might need to swap access pattern.

  std::vector<NvDsInferInstanceMaskInfo> objects = decodeTensorYoloFace(
      (const float*)(layer.buffer), 
      numAnchors, 
      numChannels, 
      networkInfo.width, 
      networkInfo.height, 
      detectionParams.perClassPreclusterThreshold);

  objectList.clear();
  objectList = nmsAllClasses(objects);

  return true;
}

extern "C" bool
NvDsInferParseYoloFace(std::vector<NvDsInferLayerInfo> const& outputLayersInfo, NvDsInferNetworkInfo const& networkInfo,
    NvDsInferParseDetectionParams const& detectionParams, std::vector<NvDsInferInstanceMaskInfo>& objectList)
{
  return NvDsInferParseCustomYoloFace(outputLayersInfo, networkInfo, detectionParams, objectList);
}

CHECK_CUSTOM_INSTANCE_MASK_PARSE_FUNC_PROTOTYPE(NvDsInferParseYoloFace);