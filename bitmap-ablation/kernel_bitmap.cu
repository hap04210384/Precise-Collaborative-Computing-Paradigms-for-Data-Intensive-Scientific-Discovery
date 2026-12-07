
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <stdio.h>
//=====================================================================================================================================================
#include <atlstr.h>
#include <string>
#include <iostream>
#include <fstream>
#include <omp.h>

#include <ppl.h>
#include <windows.h>  

#include <chrono>

using namespace Concurrency;

using namespace std;
const int MaxPossibleTransLength = 100000;
struct MFI
{
    int* chromosome;

    int number;
    double support;
    int progress;
    double times;
    int* ItemSets;
    string* ItemSetsStr;
    int root;
};

int MaxItemID, MinItemID, TransLengthMax, TransLengthMin; double TransLengthMean;
int** TransSetReducedRAM; double SupportThreshold; int TransSetDimensionReduced; int TransNum; int TransNumReduced;
int** TransSetReducedRAM_Binary;

//==================== bitmap (vertical bitset) version ====================
// g_Bitmap[j*BitmapWords + w] bit t == 1  <=>  reduced transaction t contains item j
unsigned* g_Bitmap = nullptr;
int BitmapWords = 0;
unsigned* d_Bitmap = nullptr;   // read-only on device, shared by all calls
unsigned short g_pop16[65536];
struct PopInit { PopInit() { for (unsigned i = 0; i < 65536; i++) { unsigned x = i, c = 0; while (x) { x &= x - 1; c++; } g_pop16[i] = (unsigned short)c; } } } g_popinit;
inline int popcnt32(unsigned x) { return g_pop16[x & 0xffff] + g_pop16[(x >> 16) & 0xffff]; }
//===========================================================================
double* Support1DReduced;
int nutlet;
int* nutletList;

MFI* itemsetStack;
int* itemsetStackTop;
LONG* itemsetStackTopLock;
int itemsetStackSize = 1000000;

MFI* MFIsStack;
int* MFIsStackTop;
LONG* MFIsStackTopLock;
int MFIsStackSize = 1000000;

int MaximalPopulationSize = 0;
MFI* MaximalPopulation;

//==================================================
int CPUphysicalCores;
int CPUlogicalCores;

float CollaborationRate;
float* CPU_test_duration;
float* GPU_test_duration;
//=====================================================================================================================================================
// 根据计算能力获取每个SM的CUDA核心数
int getCoresPerSM(int major, int minor)
{
    switch (major)
    {
    case 2: return (minor == 0) ? 32 : 48; // Fermi
    case 3: return 192; // Kepler
    case 5: return 128; // Maxwell
    case 6: return 128; // Pascal
    case 7: return 64;  // Volta
    case 8: return 128;  // Ampere
    case 9: return 128; // Ada Lovelace
    case 10: return 192; // Blackwell (示例，需以NVIDIA官方数据为准)
    default: return -1; // 未知架构
    }
}//=====================================================================================================================================================
__device__ cudaError_t cudaStatus;
__device__ int* d_TransSetReducedRAM;
//======================================================================================================================================================
void GetCPUCoreInfo(int& physicalCores, int& logicalCores) {
    // 1. 初始化参数
    physicalCores = 0;
    logicalCores = 0;

    // 2. 获取逻辑核心数（超线程数）
    SYSTEM_INFO sysInfo{};
    GetSystemInfo(&sysInfo);
    logicalCores = sysInfo.dwNumberOfProcessors;

    // 3. 获取物理核心数（简化版逻辑）
    DWORD bufferSize = 0;
    // 先调用获取所需缓冲区大小
    GetLogicalProcessorInformation(NULL, &bufferSize);
    // 分配缓冲区内存（简单数组，无需复杂类型）
    char* buffer = new char[bufferSize];
    // 获取处理器信息
    GetLogicalProcessorInformation((SYSTEM_LOGICAL_PROCESSOR_INFORMATION*)buffer, &bufferSize);

    // 4. 遍历统计物理核心数
    SYSTEM_LOGICAL_PROCESSOR_INFORMATION* info = (SYSTEM_LOGICAL_PROCESSOR_INFORMATION*)buffer;
    DWORD infoCount = bufferSize / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION);
    for (DWORD i = 0; i < infoCount; i++) {
        if (info[i].Relationship == RelationProcessorCore) {
            physicalCores++;
        }
    }

    // 5. 释放内存，避免泄漏
    delete[] buffer;
}
//=====================================================================================================================================================
void GetTransSetSize(CString TransSet)
{
    MaxItemID = 0;
    MinItemID = INT_MAX;
    TransNum = 0;
    TransLengthMax = 0;
    TransLengthMin = INT_MAX;
    TransLengthMean = 0;

    ifstream infile(TransSet);
    string line_string;
    int* transaction = new int[MaxPossibleTransLength];
    while (std::getline(infile, line_string))
    {
        transaction[0] = 0;
        bool is_new = true;
        for (int i = 0; line_string[i] != '\0'; i++)
        {
            if (line_string[i] != ' ')
            {
                if (is_new)
                {
                    transaction[0]++;
                    transaction[transaction[0]] = int(line_string[i]) - 48;
                    is_new = false;
                }
                else
                {
                    transaction[transaction[0]] = transaction[transaction[0]] * 10 + static_cast<int>(line_string[i] - 48);
                }
            }
            else
            {
                is_new = true;
            }
        }

        //cout << TransactionsNum + 1 << "th: " << transaction[0] << ": ";
        for (int i = 1; i <= transaction[0]; i++)
        {
            if (transaction[i] < MinItemID) MinItemID = transaction[i];
            if (transaction[i] > MaxItemID) MaxItemID = transaction[i];

            //cout << transaction[i] << " ";
        }
        //cout << endl;

        if (transaction[0] < TransLengthMin) TransLengthMin = transaction[0];
        if (transaction[0] > TransLengthMax) TransLengthMax = transaction[0];
        TransLengthMean = TransLengthMean + transaction[0];
        TransNum++;
    }
    infile.close();

    if (MinItemID == 0) MaxItemID = MaxItemID + 1;
    if (TransNum > 0) TransLengthMean = TransLengthMean / TransNum;
    cout << endl << "TransNum:" << TransNum << endl;
    delete[] transaction;
}

void get_d_TransSetReducedRAM()
{
    //设备端分配连续内存
    cudaStatus = cudaMalloc(&d_TransSetReducedRAM, TransNumReduced * (TransSetDimensionReduced + 1) * sizeof(int));
    if (cudaStatus != cudaSuccess) {
        cout << "设备端TransSetReducedDevice连续内存分配失败: " << cudaGetErrorString(cudaStatus) << endl << endl;
        return;
    }

    //逐行将主机端数据复制到设备端的连续内存
    size_t rowSize = (TransSetDimensionReduced + 1) * sizeof(int);
    for (int i = 0; i < TransNumReduced; ++i)
    {
        //检查主机端每行指针是否有效
        if (!TransSetReducedRAM[i])
        {
            cout << "主机端第" << i << "行指针无效" << endl << endl;
            // 释放已分配的设备内存
            cudaFree(TransSetReducedRAM);
            TransSetReducedRAM = nullptr;
            return;
        }

        //计算当前行在设备端连续内存中的起始地址
        int* d_row_start = d_TransSetReducedRAM + i * (TransSetDimensionReduced + 1);

        //复制当前行数据到设备端
        cudaStatus = cudaMemcpy(d_row_start, TransSetReducedRAM[i], rowSize, cudaMemcpyHostToDevice);
        if (cudaStatus != cudaSuccess)
        {
            cout << "第" << i << "行数据传输失败: " << cudaGetErrorString(cudaStatus) << endl << endl;
            // 释放已分配的设备内存
            cudaFree(d_TransSetReducedRAM);
            d_TransSetReducedRAM = nullptr;
            return;
        }
    }
    cout << endl;
}

//=====================================================================================================================================================
void BuildBitmap()
{
    BitmapWords = (TransNumReduced + 31) / 32;
    g_Bitmap = new unsigned[(size_t)(TransSetDimensionReduced + 1) * BitmapWords]();
    for (int t = 0; t < TransNumReduced; t++)
    {
        int w = t >> 5;
        unsigned m = 1u << (t & 31);
        for (int k = 1; k <= TransSetReducedRAM[t][0]; k++)
        {
            int j = TransSetReducedRAM[t][k];
            g_Bitmap[(size_t)j * BitmapWords + w] |= m;
        }
    }
}

void get_d_Bitmap()
{
    cudaStatus = cudaMalloc(&d_Bitmap, (size_t)(TransSetDimensionReduced + 1) * BitmapWords * sizeof(unsigned));
    if (cudaStatus != cudaSuccess) {
        cout << "设备端Bitmap内存分配失败: " << cudaGetErrorString(cudaStatus) << endl << endl;
        return;
    }
    cudaStatus = cudaMemcpy(d_Bitmap, g_Bitmap, (size_t)(TransSetDimensionReduced + 1) * BitmapWords * sizeof(unsigned), cudaMemcpyHostToDevice);
    if (cudaStatus != cudaSuccess) {
        cout << "Bitmap数据传输失败: " << cudaGetErrorString(cudaStatus) << endl << endl;
        return;
    }
}
//=====================================================================================================================================================
void getSupportItem(MFI NewOne, double* SupportItem)
{
    // candidate mask = AND of the bitmaps of all items in NewOne
    __declspec(thread) static unsigned* tlsMask = nullptr;
    __declspec(thread) static size_t tlsCap = 0;
    if (tlsCap < (size_t)BitmapWords) { delete[] tlsMask; tlsMask = new unsigned[BitmapWords]; tlsCap = BitmapWords; }
    unsigned* mask = tlsMask;

    bool first = true;
    for (int j = 1; j <= TransSetDimensionReduced; j++)
    {
        if (NewOne.chromosome[j] > 0)
        {
            const unsigned* bj = g_Bitmap + (size_t)j * BitmapWords;
            if (first) { memcpy(mask, bj, BitmapWords * sizeof(unsigned)); first = false; }
            else { for (int w = 0; w < BitmapWords; w++) mask[w] &= bj[w]; }
        }
    }

    for (int i = 1; i <= TransSetDimensionReduced; i++)
    {
        const unsigned* bi = g_Bitmap + (size_t)i * BitmapWords;
        int cnt = 0;
        for (int w = 0; w < BitmapWords; w++) cnt += popcnt32(mask[w] & bi[w]);
        SupportItem[i] = cnt / (double)TransNum;
    }

    SupportItem[0] = 0;
    for (int i = 1; i <= TransSetDimensionReduced; i++)
        if (SupportItem[i] >= SupportThreshold)  SupportItem[0]++;
}

__global__ void bitmapMaskKernel(unsigned* d_Mask, const unsigned* d_Bitmap, const int* d_Chromosome, int dim, int words)
{
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= words) return;
    unsigned m = 0xffffffffu;
    for (int j = 1; j <= dim; j++)
        if (d_Chromosome[j] > 0) m &= d_Bitmap[(size_t)j * words + w];
    d_Mask[w] = m;
}

__global__ void bitmapCountKernel(int* d_Support, const unsigned* d_Mask, const unsigned* d_Bitmap, int dim, int words)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long total = (long)dim * words;
    if (idx >= total) return;
    int i = (int)(idx / words) + 1;
    int w = (int)(idx % words);
    int c = __popc(d_Mask[w] & d_Bitmap[(size_t)i * words + w]);
    if (c) atomicAdd(&d_Support[i], c);
}

void getSupportItemCuda(MFI NewOne, double* SupportItem)
{
    // per-call buffers: getSupportItemCuda may be called concurrently from multiple host threads
    int* d_ChromoInt = nullptr;
    unsigned* d_Mask = nullptr;
    int* d_SupportInt = nullptr;
    cudaMalloc(&d_ChromoInt, (TransSetDimensionReduced + 1) * sizeof(int));
    cudaMalloc(&d_Mask, BitmapWords * sizeof(unsigned));
    cudaMalloc(&d_SupportInt, (TransSetDimensionReduced + 1) * sizeof(int));

    cudaMemcpy(d_ChromoInt, NewOne.chromosome, (TransSetDimensionReduced + 1) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(d_SupportInt, 0, (TransSetDimensionReduced + 1) * sizeof(int));

    int threads = 256;
    int blocksMask = (BitmapWords + threads - 1) / threads;
    bitmapMaskKernel << < blocksMask, threads >> > (d_Mask, d_Bitmap, d_ChromoInt, TransSetDimensionReduced, BitmapWords);
    long total = (long)TransSetDimensionReduced * BitmapWords;
    int blocksCount = (int)((total + threads - 1) / threads);
    bitmapCountKernel << < blocksCount, threads >> > (d_SupportInt, d_Mask, d_Bitmap, TransSetDimensionReduced, BitmapWords);
    cudaDeviceSynchronize();

    __declspec(thread) static int* tlsSup = nullptr;
    __declspec(thread) static size_t tlsSupCap = 0;
    if (tlsSupCap < (size_t)(TransSetDimensionReduced + 1)) { delete[] tlsSup; tlsSup = new int[TransSetDimensionReduced + 1]; tlsSupCap = TransSetDimensionReduced + 1; }
    cudaMemcpy(tlsSup, d_SupportInt, (TransSetDimensionReduced + 1) * sizeof(int), cudaMemcpyDeviceToHost);

    SupportItem[0] = 0;
    for (int i = 1; i <= TransSetDimensionReduced; i++)
    {
        SupportItem[i] = tlsSup[i] / (double)TransNum;
        if (SupportItem[i] >= SupportThreshold)  SupportItem[0]++;
    }

    cudaFree(d_SupportInt);
    cudaFree(d_Mask);
    cudaFree(d_ChromoInt);
}

void initializeStacks()
{
    itemsetStack = new MFI[itemsetStackSize];
    if (TransSetDimensionReduced > itemsetStackSize) { printf("TransSetDimensionReduced > itemsetStackSize !]\n"); return; }
    for (int i = 0; i < TransSetDimensionReduced; i++)
    {
        itemsetStack[i].chromosome = new int[TransSetDimensionReduced + 1];
        itemsetStack[i].chromosome[0] = 1;
        for (int j = 1; j <= TransSetDimensionReduced; j++) itemsetStack[i].chromosome[j] = 0;
        itemsetStack[i].chromosome[i + 1] = 1;
        itemsetStack[i].number = 1;
        itemsetStack[i].support = Support1DReduced[i + 1];
        itemsetStack[i].progress = i + 1;
        itemsetStack[i].root = i + 1;
    }
    itemsetStackTop = new int;
    itemsetStackTop[0] = TransSetDimensionReduced;
    itemsetStackTopLock = new LONG;
    itemsetStackTopLock[0] = 0;

    MFIsStack = new MFI[MFIsStackSize];
    MFIsStackTop = new int;
    MFIsStackTop[0] = 0;
    MFIsStackTopLock = new LONG;
    MFIsStackTopLock[0] = 0;
}

void itemsetStacksShow()
{
    cout << "itemstsStacksShow:" << endl;
    for (int i = 0; i < itemsetStackTop[0]; i++)
    {
        cout << "itemsetStack[" << i + 1 << "]." << "chromosome: [ ";
        for (int j = 0; j <= TransSetDimensionReduced; j++) cout << itemsetStack[i].chromosome[j] << " ";
        cout << "]" << ", number:" << itemsetStack[i].number << ", support:" << itemsetStack[i].support << ", progress:" << itemsetStack[i].progress << ", root:" << itemsetStack[i].root << endl;
    }
    cout << endl;
}

bool itemsetStackPush(MFI result) // 安全入栈操作
{
    while(InterlockedCompareExchange(itemsetStackTopLock, 1, 0) != 0) {}
    if (itemsetStackTop[0] >= itemsetStackSize)
    {
        //printf("itemsetStackPush(): itemsetStackTop[0] >= itemsetStackSize !!!\n");
        itemsetStackTopLock[0] = 0;
        return false;
    }
    else
    {
        itemsetStack[itemsetStackTop[0]] = result;
        //printf("          itemsetStackPush() -> itemsetStackTop:%d,support:%f, [ ", itemsetStackTop[0], itemsetStack[itemsetStackTop[0]].support); for (int i = 0; i <= TransSetDimensionReduced; i++) printf("%d ", itemsetStack[itemsetStackTop[0]].chromosome[i]);  printf("]\n");
        itemsetStackTop[0]++;
        itemsetStackTopLock[0] = 0;
        return true;
    }
}

bool itemsetStackPop(MFI* result) // 安全出栈操作
{
    while (InterlockedCompareExchange(itemsetStackTopLock, 1, 0) != 0) {}
    if (itemsetStackTop[0] <= 0)
    {
        //printf("itemsetStackPop(): itemsetStackTop[0] <= 0 !!!\n");
        itemsetStackTopLock[0] = 0;
        return false;
    }
    else
    {
        result[0] = itemsetStack[itemsetStackTop[0] - 1];
        //printf("itemsetStackPop(): itemsetStackTop:%d,support:%f, [ ", itemsetStackTop[0] - 1, result[0].support); for (int i = 0; i <= TransSetDimensionReduced; i++) printf("%d ", result[0].chromosome[i]);  printf("]\n");
        itemsetStackTop[0]--;
        itemsetStackTopLock[0] = 0;
        return true;
    }
}

bool MFIstackPush(int parallelID, MFI result) // MFI安全入栈操作
{
    while (InterlockedCompareExchange(MFIsStackTopLock, 1, 0) != 0) {}
    if (MFIsStackTop[0] >= MFIsStackSize)
    {
        printf("MFIstackPush(): MFIsStackTop[0] >= MFIsStackSize !!!\n");
        MFIsStackTopLock[0] = 0;
        return false;
    }
    else
    {
        MFIsStack[MFIsStackTop[0]] = result;
        //printf("parallel-%d: MFIstackPush(): %d: %d -> [ %d: ", parallelID, MFIsStackTop[0] + 1, MFIsStack[MFIsStackTop[0]].root, MFIsStack[MFIsStackTop[0]].chromosome[0]); for (int i = 1; i <= TransSetDimensionReduced; i++) printf("%d ", MFIsStack[MFIsStackTop[0]].chromosome[i]); printf("]\n");
        MFIsStackTop[0]++;
        MFIsStackTopLock[0] = 0;
        return true;
    }
}

float getActualSpeedupRatio(int CPU_parallel_num)
{
    CPU_test_duration = new float[/*CPUphysicalCores*/CPUlogicalCores];
    GPU_test_duration = new float[/*CPUphysicalCores*/CPUlogicalCores];
    for (int i = 0; i < /*CPUphysicalCores*/CPUlogicalCores; i++)
    {
        CPU_test_duration[i] = 0;
        GPU_test_duration[i] = 0;
    }

    parallel_for
    (0, CPU_parallel_num, [](int parallelID)
        {
            MFI newOne;
            newOne.chromosome = new int[TransSetDimensionReduced + 1];
            newOne.chromosome[0] = 1;
            for (int j = 1; j <= TransSetDimensionReduced; j++) newOne.chromosome[j] = 0;
            newOne.chromosome[1] = 1;
            newOne.number = 1;
            newOne.support = Support1DReduced[1];
            newOne.progress = 1;
            newOne.root = 1;

            double* SupportItem = new double[(TransSetDimensionReduced + 1)];
            int times = 10;

            auto t1 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < times; i++)  getSupportItem(newOne, SupportItem);
            auto t2 = std::chrono::high_resolution_clock::now();
            float CPU_time = std::chrono::duration<float, std::milli>(t2 - t1).count();

            auto t3 = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < times; i++)  getSupportItemCuda(newOne, SupportItem);
            auto t4 = std::chrono::high_resolution_clock::now();
            float GPU_time = std::chrono::duration<float, std::milli>(t4 - t3).count();

            CPU_test_duration[parallelID] = CPU_time;
            GPU_test_duration[parallelID] = GPU_time;

            delete[] newOne.chromosome;
        }
    );

    for (int i = 1; i < CPUphysicalCores; i++)
    {
        CPU_test_duration[0] = CPU_test_duration[0] + CPU_test_duration[i];
        GPU_test_duration[0] = GPU_test_duration[0] + GPU_test_duration[i];
    }

    float percentage = 100 * GPU_test_duration[0] / (CPU_test_duration[0] + GPU_test_duration[0]);
    cout << "CPU_test_duration：" << CPU_test_duration[0] << "; GPU_test_duration:" << GPU_test_duration[0] << "; percentage:" << percentage << endl << endl;
    
    return percentage;
}

//=====================================================================================================================================================
int main()
{
    int deviceCount;
    cudaGetDeviceCount(&deviceCount);//获取与显示显卡信息
    for (int i = 0; i < deviceCount; ++i)
    {
        cudaDeviceProp deviceProp;
        cudaGetDeviceProperties(&deviceProp, i);
        cout << "GPU " << i << ": " << deviceProp.name << endl;
        cout << "  multiProcessorCount： " << deviceProp.multiProcessorCount << endl;
        cout << "  maxThreadsPerMultiProcessor： " << deviceProp.maxThreadsPerMultiProcessor << endl;
        cout << "  warpSize： " << deviceProp.warpSize << endl;
        cout << "  maxThreadsPerBlock： " << deviceProp.maxThreadsPerBlock << endl << endl;

        cout << "设备 " << i << ": " << deviceProp.name << endl;
        cout << "  计算能力: " << deviceProp.major << "." << deviceProp.minor << endl;
        cout << "  多处理器数量: " << deviceProp.multiProcessorCount << endl;

        int coresPerSM = getCoresPerSM(deviceProp.major, deviceProp.minor);
        if (coresPerSM == -1) {
            cout << "  未知架构，无法计算CUDA核心数" << endl;
        }
        else {
            int totalCores = coresPerSM * deviceProp.multiProcessorCount;
            cout << "  每个SM的CUDA核心数: " << coresPerSM << endl;
            cout << "  总CUDA核心数: " << totalCores << endl;
        }
        cout << endl;
    }
    
    GetCPUCoreInfo(CPUphysicalCores, CPUlogicalCores);
    cout << "CPU: 物理核心数：" << CPUphysicalCores << ", 逻辑核心数（超线程数）：" << CPUlogicalCores << endl;
    cout << "=====================================================================================================" << endl;

    clock_t tic, toc;
    tic = clock();
    double CPUTimePre;
    double CPUTime;

    //CString TransSet = _T("..\\TransactionSets\\chess.txt"); SupportThreshold = 0.95;
    //CString TransSet = _T("..\\TransactionSets\\connect.txt"); SupportThreshold = 0.965;
    //CString TransSet = _T("..\\TransactionSets\\mushroom.txt"); SupportThreshold = 0.52;
    //CString TransSet = _T("..\\TransactionSets\\T10I4D100K.txt"); SupportThreshold = 0.0225;
    //CString TransSet = _T("..\\TransactionSets\\retail.txt"); SupportThreshold = 0.00125;

    //CString TransSet = _T("..\\TransactionSets\\accidents.txt"); SupportThreshold = 0.5;
    //CString TransSet = _T("..\\TransactionSets\\pumsb_star.txt"); SupportThreshold = 0.275;
    //CString TransSet = _T("..\\TransactionSets\\pumsb.txt"); SupportThreshold = 0.8;
    //CString TransSet = _T("..\\TransactionSets\\T40I10D100K.txt"); SupportThreshold = 0.025;
    //CString TransSet = _T("..\\TransactionSets\\kosarak.txt"); SupportThreshold = 0.0024;


    //CString TransSet = _T("..\\TransactionSets\\TCGA_BRCA_trans.txt"); SupportThreshold = 0.75;
    //CString TransSet = _T("..\\TransactionSets\\TCGA_BRCA_trans(-nutlet).txt"); SupportThreshold = 0.51;

    // bitmap-redo: dataset and threshold come from the command line:
    //   OWE_bitmap.exe "..\TransactionSets\chess.txt" 0.95
    CString TransSet;
    if (__argc > 2) { TransSet = CString(__argv[1]); SupportThreshold = atof(__argv[2]); }
    else { TransSet = _T("..\\TransactionSets\\TCGA_BRCA_trans(-nutlet).txt"); SupportThreshold = 0.51; }
    
    //=====================================================================================================================================================

    CString ItemStrIndex = _T("..\\ItemIndex.txt");
    //=====================================================================================================================================================
    CString OutputResult;//生成结果文件
    OutputResult.Format(_T("%s-%f=Result.txt"), TransSet, SupportThreshold);
    //=====================================================================================================================================================
    GetTransSetSize(TransSet);//以扫描的方式获取事务集轮廓
    //=====================================================================================================================================================
    double* Support1D = new double[MaxItemID + 1];//扫描事务集生成1维支持度
    for (int i = 0; i <= MaxItemID; i++) Support1D[i] = 0;

    ifstream infile(TransSet);
    string line_string;
    int* transaction = new int[TransLengthMax + 1];
    while (getline(infile, line_string))
    {
        transaction[0] = 0;
        bool is_new = true;
        for (int i = 0; line_string[i] != '\0'; i++)
        {
            if (line_string[i] != ' ')
            {
                if (is_new)
                {
                    transaction[0]++;
                    transaction[transaction[0]] = int(line_string[i]) - 48;
                    is_new = false;
                }
                else
                {
                    transaction[transaction[0]] = transaction[transaction[0]] * 10 + static_cast<int>(line_string[i] - 48);
                }
            }
            else
            {
                is_new = true;
            }
        }

        for (int i = 1; i <= transaction[0]; i++)
        {
            if (MinItemID == 0) transaction[i]++;
            bool IsRepeat = false;
            for (int j = 1; j <= i - 1; j++) if (transaction[i] == transaction[j]) IsRepeat = true;
            if (!IsRepeat) Support1D[transaction[i]]++;
        }
    }
    infile.close();

    cout << "Support1D: ";
    //for (int i = 0; i <= MaxItemID; i++) cout << Support1D[i] << " ";
    cout << endl;
    //=====================================================================================================================================================
    TransSetDimensionReduced = 0;//获取Support1DReduced长度，支持度归一化，
    for (int i = 0; i <= MaxItemID; i++)
    {
        Support1D[i] = Support1D[i] / TransNum;
        //if ((Support1D[i] >= SupportThreshold)) TransSetDimensionReduced++;
        if ((Support1D[i] >= SupportThreshold) && (Support1D[i] < 1)) TransSetDimensionReduced++;//过滤掉果仁
    }
    if (TransSetDimensionReduced == 0)
    {
        cout << endl << "TransSetDimensionReduced == 0, no result!" << endl;
        return 0;
    }
    cout << "TransSetDimensionReduced: " << TransSetDimensionReduced;
    //=====================================================================================================================================================
    Support1DReduced = new double[TransSetDimensionReduced + 1];//生成精简1项集 
    int* Support1DReducedItemIndex = new int[TransSetDimensionReduced + 1];
    for (int i = 0; i <= TransSetDimensionReduced; i++)
    {
        Support1DReduced[i] = 0;
        Support1DReducedItemIndex[i] = 0;
    }
    double* Support1DReducedItemIndexReverse = new double[MaxItemID + 1];
    for (int i = 0; i <= MaxItemID; i++) Support1DReducedItemIndexReverse[i] = 0;
    int j = 0;
    double ItemSupportMin = 1;
    double ItemSupportMax = 0;
    int TransSetDimension = 0;
    nutlet = 0;
    for (int i = 1; i <= MaxItemID; i++)
    {
        if (Support1D[i] == 1.0) nutlet++;

        //if ((Support1D[i] >= SupportThreshold))
        if ((Support1D[i] >= SupportThreshold)&&(Support1D[i] < 1))//过滤掉果仁
        {
            j++;
            Support1DReduced[j] = Support1D[i];
            Support1DReducedItemIndex[j] = i;
            Support1DReducedItemIndexReverse[i] = j;
        }
        if (Support1D[i] < ItemSupportMin && Support1D[i] > 0) ItemSupportMin = Support1D[i];
        if (Support1D[i] > ItemSupportMax) ItemSupportMax = Support1D[i];
        if (Support1D[i] > 0) TransSetDimension++;
    }
    cout << endl << "Support1DReduced: ";
    //for (int i = 0; i <= TransSetDimensionReduced; i++) cout << Support1DReduced[i] << " ";
    cout << endl << "Support1DReducedItemIndex: ";
    //for (int i = 0; i <= TransSetDimensionReduced; i++) cout << Support1DReducedItemIndex[i] << " ";
    cout << endl << "Support1DReducedItemIndexReverse: ";
    //for (int i = 0; i <= MaxItemID; i++) cout << Support1DReducedItemIndexReverse[i] << " ";

    if (nutlet > 0)
    {
        nutletList = new int[nutlet];
        j = 0;
        for (int i = 1; i <= MaxItemID; i++)
        {
            if (Support1D[i] == 1)
            {
                nutletList[j] = i;
                j++;
            }
        }
        cout << endl << "nutlet: " << nutlet << " -> { "; for (int i = 0; i < nutlet; i++) cout << nutletList[i] << " "; cout << "}";
    }

    //=====================================================================================================================================================
    CString TransSetReduced = _T("..\\TransSetReduced.txt");//扫描事务集生成精简事务集文件，使用新ItemID
    ofstream outfile(TransSetReduced);
    ifstream infile2(TransSet);
    TransNumReduced = 0;
    int TransLengthMaxReduced = 0;
    int TransLengthMinReduced = INT_MAX;
    double TransLengthMeanReduced = 0;

    while (getline(infile2, line_string))
    {
        transaction[0] = 0;
        bool is_new = true;
        for (int i = 0; line_string[i] != '\0'; i++)
        {
            if (line_string[i] != ' ')
            {
                if (is_new)
                {
                    transaction[0]++;
                    transaction[transaction[0]] = int(line_string[i]) - 48;
                    is_new = false;
                }
                else
                {
                    transaction[transaction[0]] = transaction[transaction[0]] * 10 + static_cast<int>(line_string[i] - 48);
                }
            }
            else
            {
                is_new = true;
            }
        }
        int WriteTimes = 0;
        for (int i = 1; i <= transaction[0]; i++)
        {
            if (MinItemID == 0) transaction[i]++;
            int IsRepeat = 0;
            for (int j = 1; j <= i - 1; j++)
            {
                if (transaction[i] == transaction[j]) IsRepeat = 1;
            }
            //if ((Support1D[transaction[i]] >= SupportThreshold) && (IsRepeat == 0))
            if ((Support1D[transaction[i]] >= SupportThreshold) && (Support1D[transaction[i]] < 1) && (IsRepeat == 0))//过滤掉果仁
            {
                outfile << Support1DReducedItemIndexReverse[transaction[i]];
                if (i < transaction[0]) outfile << " ";
                WriteTimes = WriteTimes + 1;
                TransLengthMeanReduced = TransLengthMeanReduced + 1;
            }
        }
        if (WriteTimes > 0)
        {
            outfile << endl;
            TransNumReduced = TransNumReduced + 1;
        }
        if ((WriteTimes < TransLengthMinReduced) && (WriteTimes > 0)) TransLengthMinReduced = WriteTimes;
        if (WriteTimes > TransLengthMaxReduced) TransLengthMaxReduced = WriteTimes;
    }
    TransLengthMeanReduced = TransLengthMeanReduced / TransNumReduced;
    double TransSetSizeReductionRate = TransNumReduced * TransLengthMeanReduced / TransNum / TransLengthMean;
    double DimensionReductionRate = double(TransSetDimensionReduced) / TransSetDimension;

    infile2.close();
    outfile.close(); 
    //=====================================================================================================================================================
    TransSetReducedRAM = new int* [TransNumReduced + 1];//扫描精简事务集生成内存矩阵，
    ifstream infile3(TransSetReduced);
    cout << endl << endl;
    int TransSetTh = 0;
    while (getline(infile3, line_string))
    {
        transaction[0] = 0;
        bool is_new = true;
        for (int i = 0; line_string[i] != '\0'; i++)
        {
            if (line_string[i] != ' ')
            {
                if (is_new)
                {
                    transaction[0]++;
                    transaction[transaction[0]] = int(line_string[i]) - 48;
                    is_new = false;
                }
                else
                {
                    transaction[transaction[0]] = transaction[transaction[0]] * 10 + static_cast<int>(line_string[i] - 48);
                }
            }
            else
            {
                is_new = true;
            }
        }

        TransSetReducedRAM[TransSetTh] = new int[TransSetDimensionReduced + 1];
        for (int i = 0; i < TransSetDimensionReduced + 1; i++) TransSetReducedRAM[TransSetTh][i] = 0;
        //cout << TransSetTh + 1 << "th: " << transaction[0] << ": ";
        for (int i = 0; i <= transaction[0]; i++)
        {
            TransSetReducedRAM[TransSetTh][i] = transaction[i];
            //cout << TransSetReducedRAM[TransSetTh][i]<<" ";
        }
        //cout << endl;
        TransSetTh++;
    }
    infile3.close();

    /*cout << endl << endl;
    for (int i = 0; i < TransNumReduced; i++)
    {
        cout << i + 1 << "th: " << TransSetReducedRAM[i][0] << ": ";
        for (int j = 1; j <= TransSetReducedRAM[i][0]; j++)
        {
            cout << TransSetReducedRAM[i][j] << " ";
        }
        cout << endl;
    }*/
    cout << endl;
    cout << "TransNumReduced: " << TransNumReduced << endl;
    cout << "TransSetDimensionReduced: " << TransSetDimensionReduced << endl;
    cout << "TransLengthMaxReduced: " << TransLengthMaxReduced << endl;
    cout << "TransLengthMinReduced: " << TransLengthMinReduced << endl;
    cout << "TransLengthMeanReduced: " << TransLengthMeanReduced << endl << endl;

    delete[] transaction;
    //=====================================================================================================================================================
    BuildBitmap();// build vertical bitmaps; counted as preprocessing (one-time data-structure setup)
    //=====================================================================================================================================================
    toc = clock();
    CPUTimePre = (double)(toc - tic) / CLOCKS_PER_SEC;
    //=====================================================================================================================================================
    get_d_Bitmap();
    //=====================================================================================================================================================

    initializeStacks();
    //itemsetStacksShow();

    int CPU_parallel_num = /*CPUphysicalCores*/CPUlogicalCores;
    CollaborationRate = getActualSpeedupRatio(CPU_parallel_num);

    cout << "MFIs:" << endl;
    tic = clock();

    parallel_for//正文
    (1, CPU_parallel_num + 1, [](int parallelID)
        {
            MFI popOne;
            double* SupportItem = new double[(TransSetDimensionReduced + 1)];
            while (true)
            {
                if (!itemsetStackPop(&popOne))
                {
                    if (MFIsStackTop[0] < (TransSetDimensionReduced - 1)) continue;//MFIs数量有可能小于TransSetDimensionReduced
                    else break;
                }
                else
                {
                    if ((rand() % 100 + 1) <= CollaborationRate) getSupportItem(popOne, SupportItem);
                    else getSupportItemCuda(popOne, SupportItem);

                    if (int(SupportItem[0]) == popOne.number)
                    {
                        MFIstackPush(parallelID, popOne);
                    }
                    else
                    {
                        //for (int i = popOne.progress + 1; i <= TransSetDimensionReduced; i++)//Big-endian mode 
                        for (int i = 0; i <= popOne.progress - 1; i++)//little-endian mode
                        {
                            if ((SupportItem[i] >= SupportThreshold) && (popOne.chromosome[i] == 0))
                            {
                                MFI superOne = popOne;
                                superOne.chromosome = new int[TransSetDimensionReduced + 1];
                                superOne.chromosome[0] = popOne.chromosome[0] + 1;
                                for (int j = 1; j <= TransSetDimensionReduced; j++) superOne.chromosome[j] = popOne.chromosome[j];
                                superOne.chromosome[i] = 1;
                                superOne.number = superOne.number + 1;
                                superOne.support = SupportItem[i];
                                superOne.progress = i;

                                itemsetStackPush(superOne);
                            }
                        }
                        if (popOne.number > 1) delete[] popOne.chromosome;
                    }
                }
            }
        }
    );

    toc = clock();
    CPUTime = (double)(toc - tic) / CLOCKS_PER_SEC;

    MaximalPopulationSize = MFIsStackTop[0];
    MaximalPopulation = MFIsStack;
    //=====================================================================================================================================================
    int* ItemID = new int[MaxItemID + 1]; //解码
    string* ItemCode = new string[MaxItemID + 1];
    string* ItemStr = new string[MaxItemID + 1];
    ifstream infile4(ItemStrIndex);
    for (int i = 1; i <= MaxItemID; i++)
    {
        infile4 >> ItemID[i];
        infile4 >> ItemCode[i];
        infile4 >> ItemStr[i];
    }
    infile4.close();
    for (int i = 0; i < MaximalPopulationSize; i++)
    {
        int TransLength = 0;
        MaximalPopulation[i].ItemSets = new int[TransSetDimensionReduced + 1];
        MaximalPopulation[i].ItemSetsStr = new string[TransSetDimensionReduced + 1];
        for (int j = 1; j <= TransSetDimensionReduced; j++)
        {
            if (MaximalPopulation[i].chromosome[j] != 0)
            {
                TransLength++;

                MaximalPopulation[i].ItemSets[TransLength] = Support1DReducedItemIndex[j];
                MaximalPopulation[i].ItemSetsStr[TransLength] = ItemStr[Support1DReducedItemIndex[j]];
            }
        }
        MaximalPopulation[i].times = int(MaximalPopulation[i].support * TransNum + 0.5);
    }
    for (int i = 0; i < MaximalPopulationSize - 1; i++) //sorting by support//按support排序
    {
        for (int j = 0; j < MaximalPopulationSize - i; j++)
        {
            if (MaximalPopulation[j].support < MaximalPopulation[j + 1].support)
            {
                MFI ExOne = MaximalPopulation[j];
                MaximalPopulation[j] = MaximalPopulation[j + 1];
                MaximalPopulation[j + 1] = ExOne;
            }
        }
    }

    int TotalItemsAllMFIs = 0;
    for (int i = 0; i < MaximalPopulationSize; i++)//The total number of items in all MFIs
    {
        TotalItemsAllMFIs = TotalItemsAllMFIs + MaximalPopulation[i].number;
    }

    //=====================================================================================================================================================
    ofstream outfile2(OutputResult); //生成结果文件

    outfile2 << "TransSet: " << CStringA(TransSet) << endl;
    outfile2 << "ItemStrIndex: " << CStringA(ItemStrIndex) << endl << endl;

    outfile2 << "MinItemID: " << MinItemID << endl;
    outfile2 << "MaxItemID: " << MaxItemID << endl;
    outfile2 << "TransNum: " << TransNum << endl;
    outfile2 << "TransSetDimension: " << TransSetDimension << endl;
    outfile2 << "TransLengthMin: " << TransLengthMin << endl;
    outfile2 << "TransLengthMax: " << TransLengthMax << endl;
    outfile2 << "TransLengthMean: " << TransLengthMean << endl;
    outfile2 << "MinItemSupport: " << ItemSupportMin << endl;
    outfile2 << "MaxItemSupport: " << ItemSupportMax << endl;
    outfile2 << "nutlet: " << nutlet << endl;
    outfile2 << endl;

    outfile2 << "SupportThreshold: " << SupportThreshold << endl;

    outfile2 << endl;
    outfile2 << "TransNumReduced: " << TransNumReduced << endl;
    outfile2 << "TransSetDimensionReduced: " << TransSetDimensionReduced << endl;
    outfile2 << "TransLengthMinReduced: " << TransLengthMinReduced << endl;
    outfile2 << "TransLengthMaxReduced: " << TransLengthMaxReduced << endl;
    outfile2 << "TransLengthMeanReduced: " << TransLengthMeanReduced << endl;
    outfile2 << "TransSetSizeReductionRate: " << TransSetSizeReductionRate << endl;
    outfile2 << "DimensionReductionRate: " << DimensionReductionRate << endl;
    outfile2 << "TransSetReduced: " << CStringA(TransSetReduced) << endl;
    outfile2 << "CollaborationRate: " << CollaborationRate << endl;

    outfile2 << endl;
    outfile2 << "MaximalPopulationSize: " << MaximalPopulationSize << endl;
    outfile2 << "TotalItemsAllMFIs: " << TotalItemsAllMFIs << endl;
    outfile2 << "OutputResult: " << CStringA(OutputResult) << endl;
    outfile2 << "CPUTimePre: " << CPUTimePre << "s" << endl;
    outfile2 << "CPUTime: " << CPUTime << "s" << endl;
    outfile2 << "totalCPUTime: " << CPUTimePre + CPUTime << "s" << endl;
    outfile2 << endl;
    outfile2 << endl;

    if (nutlet > 0)
    {
        outfile2 << "nutletList: { ";
        for (int i = 0; i < nutlet; i++) outfile2 << nutletList[i] << " ";
        outfile2 << "}" << endl << endl;
    }

    for (int i = 0; i < MaximalPopulationSize; i++)
    {
        outfile2 << i + 1 << ": " << MaximalPopulation[i].number << " { ";
        for (int j = 1; j <= MaximalPopulation[i].number; j++)
        {
            if (MinItemID == 0) MaximalPopulation[i].ItemSets[j] = MaximalPopulation[i].ItemSets[j] - 1;
            if (j < MaximalPopulation[i].number) outfile2 << MaximalPopulation[i].ItemSets[j] << " ";
            else outfile2 << MaximalPopulation[i].ItemSets[j];
        }
        if (nutlet > 0) outfile2 << " nutletList";
        outfile2 << " }";
        outfile2 << "     support: " << MaximalPopulation[i].support << "     times : " << MaximalPopulation[i].times << "     { ";
        for (int j = 1; j <= MaximalPopulation[i].number; j++)
        {
            if (j < MaximalPopulation[i].number) outfile2 << MaximalPopulation[i].ItemSetsStr[j] << ",   ";
            else outfile2 << MaximalPopulation[i].ItemSetsStr[j];

        }
        outfile2 << " }" << endl;
    }
    outfile2 << endl;
    outfile2.close();
    //=====================================================================================================================================================
    cout << endl << "//======以结果文件格式打印输出======" << endl << endl;
    cout << "TransSet: " << CStringA(TransSet) << endl;
    cout << "ItemStrIndex: " << CStringA(ItemStrIndex) << endl << endl;

    cout << "MinItemID: " << MinItemID << endl;
    cout << "MaxItemID: " << MaxItemID << endl;
    cout << "TransNum: " << TransNum << endl;
    cout << "TransSetDimension: " << TransSetDimension << endl;
    cout << "TransLengthMin: " << TransLengthMin << endl;
    cout << "TransLengthMax: " << TransLengthMax << endl;
    cout << "TransLengthMean: " << TransLengthMean << endl;
    cout << "MinItemSupport: " << ItemSupportMin << endl;
    cout << "MaxItemSupport: " << ItemSupportMax << endl;
    cout << "nutlet: " << nutlet << endl;
    cout << endl;

    cout << "SupportThreshold: " << SupportThreshold << endl;

    cout << endl;
    cout << "TransNumReduced: " << TransNumReduced << endl;
    cout << "TransSetDimensionReduced: " << TransSetDimensionReduced << endl;
    cout << "TransLengthMinReduced: " << TransLengthMinReduced << endl;
    cout << "TransLengthMaxReduced: " << TransLengthMaxReduced << endl;
    cout << "TransLengthMeanReduced: " << TransLengthMeanReduced << endl;
    cout << "TransSetSizeReductionRate: " << TransSetSizeReductionRate << endl;
    cout << "DimensionReductionRate: " << DimensionReductionRate << endl;
    cout << "TransSetReduced: " << CStringA(TransSetReduced) << endl;
    cout << "CollaborationRate: " << CollaborationRate << endl;

    cout << endl;
    cout << "MaximalPopulationSize: " << MaximalPopulationSize << endl;
    cout << "TotalItemsAllMFIs: " << TotalItemsAllMFIs << endl;
    cout << "OutputResult: " << CStringA(OutputResult) << endl;
    cout << "CPUTimePre: " << CPUTimePre << "s" << endl;
    cout << "CPUTime: " << CPUTime << "s" << endl;
    cout << "totalCPUTime: " << CPUTimePre + CPUTime << "s" << endl;
    cout << endl;
    cout << endl;

    if (nutlet > 0)
    {
        cout << "nutletList: { ";
        for (int i = 0; i < nutlet; i++) cout << nutletList[i] << " ";
        cout << "}" << endl << endl;
    }

    for (int i = 0; i < MaximalPopulationSize; i++)
    {
        cout << i + 1 << ": " << MaximalPopulation[i].number << " { ";
        for (int j = 1; j <= MaximalPopulation[i].number; j++)
        {
            if (MinItemID == 0) MaximalPopulation[i].ItemSets[j] = MaximalPopulation[i].ItemSets[j] - 1;
            if (j < MaximalPopulation[i].number) cout << MaximalPopulation[i].ItemSets[j] << " ";
            else cout << MaximalPopulation[i].ItemSets[j];
        }
        if (nutlet > 0) cout << " nutletList";
        cout << " }";
        cout << "     support: " << MaximalPopulation[i].support << "     times : " << MaximalPopulation[i].times << "     { ";
        for (int j = 1; j <= MaximalPopulation[i].number; j++)
        {
            if (j < MaximalPopulation[i].number) cout << MaximalPopulation[i].ItemSetsStr[j] << ",   ";
            else cout << MaximalPopulation[i].ItemSetsStr[j];

        }
        cout << " }" << endl;
    }
    cout << endl;
    //system("pause");
    //=====================================================================================================================================================
    return 0;
}


