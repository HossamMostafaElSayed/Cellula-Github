import 'dart:convert';
import 'package:flutter/foundation.dart';
import 'package:http/http.dart' as http;
import 'package:path/path.dart' as p;

/// Result returned from the /predict/json endpoint.
class SegmentationResult {
  final Uint8List maskPng;
  final Uint8List overlayPng;
  final int waterPixels;
  final int totalPixels;
  final double waterPercentage;
  final List<int> imageSize;

  SegmentationResult({
    required this.maskPng,
    required this.overlayPng,
    required this.waterPixels,
    required this.totalPixels,
    required this.waterPercentage,
    required this.imageSize,
  });

  factory SegmentationResult.fromJson(Map<String, dynamic> json) {
    return SegmentationResult(
      maskPng: base64Decode(json['mask_png_base64']),
      overlayPng: base64Decode(json['overlay_png_base64']),
      waterPixels: json['water_pixels'],
      totalPixels: json['total_pixels'],
      waterPercentage: (json['water_percentage'] as num).toDouble(),
      imageSize: List<int>.from(json['image_size']),
    );
  }
}

/// Service that communicates with the Flask backend.
class ApiService {
  // Desktop/web default to localhost.
  String baseUrl;

  ApiService({String? baseUrl}) : baseUrl = baseUrl ?? defaultBaseUrl();

  static String defaultBaseUrl() {
    if (kIsWeb) return 'http://localhost:8000';
    return 'http://localhost:8000';
  }

  /// Check if the backend is reachable.
  Future<bool> healthCheck() async {
    try {
      final response = await http
          .get(Uri.parse('$baseUrl/health'))
          .timeout(const Duration(seconds: 5));
      return response.statusCode == 200;
    } catch (_) {
      return false;
    }
  }

  /// Upload a TIFF file and get full segmentation results as JSON.
  Future<SegmentationResult> predict(
    String filePath,
    Uint8List fileBytes, {
    double threshold = 0.5,
  }) async {
    final uri = Uri.parse('$baseUrl/predict/json');
    final request = http.MultipartRequest('POST', uri);

    request.files.add(http.MultipartFile.fromBytes(
      'file',
      fileBytes,
      filename: p.basename(filePath),
    ));
    request.fields['threshold'] = threshold.toString();

    http.StreamedResponse streamed;
    try {
      streamed = await request.send().timeout(const Duration(seconds: 30));
    } catch (e) {
      throw Exception(
        'Network error while calling $uri. Check backend is running and Server URL is correct. Original error: $e',
      );
    }

    final response = await http.Response.fromStream(streamed);

    if (response.statusCode != 200) {
      throw Exception('Server error ${response.statusCode}: ${response.body}');
    }

    final jsonBody = jsonDecode(response.body) as Map<String, dynamic>;
    return SegmentationResult.fromJson(jsonBody);
  }
}
