#ifndef vent_h
#define vent_h

#include <stdio.h>
#include <vector>
#include <cuda_runtime.h>  // per cudaMallocManaged
using std::vector;

#define EMISSION_RATE_FILE_ERROR     0
#define EMISSION_RATE_FILE_OK        1

// Per poter usare __host__ / __device__ anche quando compili con g++
#ifndef __CUDACC__
  #ifndef __host__
    #define __host__
  #endif
  #ifndef __device__
    #define __device__
  #endif
#endif

//---------------------------------------------------------------------------
// Rimane host-only, può continuare a usare std::vector
class TEmissionRate {
public:
    int vent_id() const {
        return _vent_id;
    }
    void set_vent_id(int id) {
        _vent_id = id;
    }
    double& operator[](int i) {
        return _emission_rate[i];
    }
    const vector<double>& emission_rate() const {
        return _emission_rate;
    }
    vector<double>& emission_rate() {
        return _emission_rate;
    }
    unsigned int size() const {
        return (unsigned int)_emission_rate.size();
    }
    void print() const {
        printf("vent_id = %d\nemission_rate\n", _vent_id);
        for (unsigned int i = 0; i < _emission_rate.size(); i++)
            printf("%f\n", _emission_rate[i]);
    }
private:
    int _vent_id;
    vector<double> _emission_rate;
};
//---------------------------------------------------------------------------
// Versione unica di TVent, usabile anche in kernel
class TVent {
public:
    // Getter usabili sia su host che su device
    __host__ __device__ int x() const {
        return _x;
    }
    __host__ __device__ int y() const {
        return _y;
    }
    __host__ __device__ int vent_id() const {
        return _vent_id;
    }

    // Setter solo host (non marcati __device__)
    void set_x(int x) {
        _x = x;
    }
    void set_y(int y) {
        _y = y;
    }
    void set_vent_id(int id) {
        _vent_id = id;
    }

    // Inizializza _emission_rate copiando da un vector<TEmissionRate> (solo host)
    bool setEmissionRate(const vector<TEmissionRate> &er_vec, int id) {
        bool found = false;

        // se c'era già qualcosa, potresti voler fare cudaFree(_emission_rate) qui
        // (se sai che viene chiamato più volte)

        for (unsigned int i = 0; i < er_vec.size(); i++) {
            if (er_vec[i].vent_id() == id) {
                found = true;

                const vector<double> &src = er_vec[i].emission_rate();
                _emission_size = (unsigned int)src.size();

                if (_emission_size > 0) {
                    // Alloca memoria unified per i coefficienti di emissione
                    cudaMallocManaged(&_emission_rate,
                                      _emission_size * sizeof(double));

                    for (unsigned int j = 0; j < _emission_size; ++j) {
                        _emission_rate[j] = src[j];
                    }
                } else {
                    _emission_rate = nullptr;
                }
                break;
            }
        }
        return found;
    }

    // Accessori per emission_rate, usabili anche su device
    __host__ __device__ double& operator[](int i) {
        return _emission_rate[i];
    }
    __host__ __device__ const double& operator[](int i) const {
        return _emission_rate[i];
    }
    __host__ __device__ unsigned int size() const {
        return _emission_size;
    }

    // Funzione usabile anche in kernel
    __host__ __device__
    double thickness(double sim_elapsed_time,
                     double Pt,
                     unsigned int emission_time,
                     double Pac) const
    {
        unsigned int i = (unsigned int)(sim_elapsed_time / emission_time);
        if (i >= _emission_size || _emission_rate == nullptr)
            return 0.0;
        else
            return _emission_rate[i] / Pac * Pt;
    }

    // Debug solo host
    void print() const {
        printf("vent_id = %d\nemission_rate\n", _vent_id);
        for (unsigned int i = 0; i < _emission_size; i++)
            printf("%f\n", _emission_rate[i]);
    }

private:
    int _x = 0;
    int _y = 0;
    int _vent_id = 0;

    double *_emission_rate = nullptr;   // array in Unified Memory
    unsigned int _emission_size = 0;
};
//---------------------------------------------------------------------------
// Le funzioni esterne possono rimanere tali e quali
void initVents(int* Mv, int lx, int ly, vector<TVent>& vent);
void addVent(int x, int y, int vent_id, vector<TVent>& vent);
void removeLastVent(vector<TVent>& vent);
int loadEmissionRates(FILE *f, unsigned int& emission_time, vector<TEmissionRate>& er_vec, vector<TVent> &vent);
int loadOneEmissionRates(FILE *f, unsigned int vent_id, vector<TEmissionRate>& er_vec);
int defineVents(const vector<TEmissionRate>& emission_rate, vector<TVent>& vent);

void rebuildVentsMatrix(int* Mv, int lx, int ly, vector<TVent>& vent);
void saveEmissionRates(FILE *f, unsigned int emission_time, vector<TEmissionRate>& er_vec);
void printEmissionRates(unsigned int emission_time, vector<TEmissionRate>& er_vec);
//---------------------------------------------------------------------------

#endif
