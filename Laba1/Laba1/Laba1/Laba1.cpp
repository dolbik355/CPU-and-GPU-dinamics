#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <limits>
#include <algorithm> 
#include <iomanip>   
#include <fstream>    

using namespace std;
const int N = 110000;
const int M = 6;
const int K = 7;
const int MAX_ITER = 100;

float getSquaredDistance(const vector<float>& objects, int obj_idx, const vector<float>& centers, int center_idx) {
    float dist = 0.0f;
    for (int j = 0; j < M; ++j) {
        float diff = objects[obj_idx * M + j] - centers[center_idx * M + j];
        dist += diff * diff;
    }
    return dist;
}

void printDistributionGraph(const vector<int>& counts, int k) {
    int max_val = *max_element(counts.begin(), counts.end());
    if (max_val == 0) max_val = 1;

    for (int i = 0; i < k; ++i) {
        cout << "  C" << i + 1 << " [";
        int len = (int)((float)counts[i] / max_val * 30.0f);
        for (int j = 0; j < 30; ++j) {
            if (j < len) cout << "#";
            else cout << " ";
        }
        cout << "] " << counts[i] << endl;
    }
}

int main() {
    srand(static_cast<unsigned>(time(0)));

    vector<float> objects(N * M);
    vector<float> centers(K * M);
    vector<int> clusters(N, -1);

    
    for (int i = 0; i < N * M; ++i) {
        objects[i] = static_cast<float>(rand()) / RAND_MAX * 1000.0f;
    }

    
    for (int i = 0; i < K; ++i) {
        for (int j = 0; j < M; ++j) {
            centers[i * M + j] = objects[i * M + j];
        }
    }

    cout << "[TASK PARAMETERS]\n";
    cout << "--------------------------------------------------------------------------------\n";
    cout << "  Objects (N):        " << N << "\n";
    cout << "  Attributes (M):     " << M << "\n";
    cout << "  Clusters (K):       " << K << "\n";
    cout << "  Max Iterations:     " << MAX_ITER << "\n";
    cout << "--------------------------------------------------------------------------------\n\n";

    cout << "[PROCESS LOG]\n";
    cout << "Starting clustering loop...\n";
    cout << "--------------------------------------------------------------------------------\n";

    auto start_time = chrono::high_resolution_clock::now();

    int iter = 0;
    bool changed = true;
    int changes_count = 0;

    while (changed && iter < MAX_ITER) {
        changed = false;
        iter++;
        changes_count = 0;

        
        for (int i = 0; i < N; ++i) {
            float minDist = numeric_limits<float>::max();
            int bestCluster = -1;

            for (int c = 0; c < K; ++c) {
                float dist = getSquaredDistance(objects, i, centers, c);
                if (dist < minDist) {
                    minDist = dist;
                    bestCluster = c;
                }
            }

            if (clusters[i] != bestCluster) {
                clusters[i] = bestCluster;
                changed = true;
                changes_count++;
            }
        }

        
        vector<float> new_centers(K * M, 0.0f);
        vector<int> counts(K, 0);

        for (int i = 0; i < N; ++i) {
            int c = clusters[i];
            counts[c]++;
            for (int j = 0; j < M; ++j) {
                new_centers[c * M + j] += objects[i * M + j];
            }
        }

        for (int c = 0; c < K; ++c) {
            if (counts[c] > 0) {
                for (int j = 0; j < M; ++j) {
                    centers[c * M + j] = new_centers[c * M + j] / counts[c];
                }
            }
        }

        
        cout << "  ITERATION " << iter << "/" << MAX_ITER;
        cout << " | Changes: " << changes_count << " (" << fixed << setprecision(1) << (float)changes_count / N * 100 << "%)" << endl;

        printDistributionGraph(counts, K);
        cout << "--------------------------------------------------------------------------------\n";
    }

    auto end_time = chrono::high_resolution_clock::now();
    chrono::duration<double, milli> duration = end_time - start_time;

    cout << "\n================================================================================\n";
    cout << "   FINAL RESULTS\n";
    cout << "================================================================================\n";

    cout << "[STATUS]\n";
    cout << "  Finished:       " << (changed ? "No (Max Iterations reached)" : "Yes (Converged)") << "\n";
    cout << "  Iterations:     " << iter << "\n";
    cout << "  Execution Time: " << duration.count() << " ms (" << duration.count() / 1000.0 << " sec)\n";

    cout << "\n[CLUSTER STATISTICS]\n";
    cout << "--------------------------------------------------------------------------------\n";

    vector<int> final_counts(K, 0);
    for (int i = 0; i < N; ++i) {
        final_counts[clusters[i]]++;
    }

    cout << "  ID |  Count  |   %%   \n";
    cout << "----|---------|-------\n";
    for (int c = 0; c < K; ++c) {
        double percent = (double)final_counts[c] / N * 100.0;
        cout << "  " << setw(2) << c + 1 << " | " << setw(7) << final_counts[c] << " | " << setw(5) << fixed << setprecision(2) << percent << "%\n";
    }

    cout << "\n[CLUSTER CENTERS PREVIEW]\n";
    cout << "--------------------------------------------------------------------------------\n";
    cout << "  ID |   Attr 1 |   Attr 2 | ... \n";
    cout << "----|----------|----------|------\n";

    for (int c = 0; c < K; ++c) {
        cout << "  " << setw(2) << c + 1 << " | ";
        for (int j = 0; j < min(2, M); ++j) {
            cout << setw(8) << fixed << setprecision(2) << centers[c * M + j] << " | ";
        }
        cout << "...\n";
    }
    cout << "\n[EXPORT] Saving results to 'kmeans_results.csv'..." << endl;

    ofstream fout("kmeans_results.csv");
    if (fout.is_open()) {
        
        for (int d = 0; d < M; d++) fout << "Attr" << d + 1 << ",";
        fout << "Cluster\n";

        
        for (int i = 0; i < N; i++) {
            for (int d = 0; d < M; d++) {
                fout << objects[i * M + d] << ",";
            }
            fout << clusters[i] << "\n";
        }
        fout.close();
        cout << "  > File 'kmeans_results.csv' saved successfully." << endl;
        cout << "  > Run 'python plot_graph.py' to visualize." << endl;
    }
    else {
        cout << "  > Error: Could not write to file." << endl;
    }

    cout << "\n================================================================================\n";
    cout << "   PROGRAM FINISHED\n";
    cout << "================================================================================\n";

    return 0;
}