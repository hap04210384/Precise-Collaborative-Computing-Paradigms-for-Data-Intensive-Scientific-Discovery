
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

MFI** MaximalPopulationMat;
int MaximalPopulationSize = 0;
MFI* MaximalPopulation;

int MaxItemID, MinItemID, TransLengthMax, TransLengthMin; double TransLengthMean;
int** TransSetReducedRAM; double SupportThreshold; int TransSetDimensionReduced; int TransNum; int TransNumReduced;
int** TransSetReducedRAM_Binary;
double* Support1DReduced;

int* nodesNumList;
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

    //如果需要验证复制结果，必须先将数据从设备端复制回主机端
     /*int* host_temp = new int[TransNumReduced * (TransSetDimensionReduced + 1)];
    cudaMemcpy(host_temp, d_TransSetReducedRAM, TransNumReduced * (TransSetDimensionReduced + 1), cudaMemcpyDeviceToHost);
    cout << "以下为精简数据集（多值）设备数据验证显示：" << endl;
    for (int i = 0; i < 10; i++)
    {
        cout << "第" << i << "行: ";
        for (int j = 0; j <= TransSetDimensionReduced; j++) cout << host_temp[i * (TransSetDimensionReduced + 1) + j] << " ";
        cout << endl;
    }
    cout << endl;
    delete[] host_temp;*/
}

__global__ void getSupportItemCudaKernel(double* d_SupportItem, int* chromosome, int chromosomeItemsNum, int* d_TransSetReducedRAM, int TransNumReduced, int TransSetDimensionReduced)
{
    long cuda_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (cuda_id < TransNumReduced)
    {
        int find = 0;
        int TransItemNum = d_TransSetReducedRAM[cuda_id * (TransSetDimensionReduced + 1)];
        for (int i = 1; i <= TransItemNum; i++)
        {
            if (chromosome[d_TransSetReducedRAM[cuda_id * (TransSetDimensionReduced + 1) + i]] > 0) find++;
        }
        if (find == chromosomeItemsNum)
        {
            for (int i = 1; i <= TransItemNum; i++) atomicAdd(&d_SupportItem[d_TransSetReducedRAM[cuda_id * (TransSetDimensionReduced + 1) + i]], 1.0);
        }
    }
}

void getSupportItemCuda(MFI NewOne, double* SupportItem)
{
    int* chromosome;
    cudaStatus = cudaMalloc(&chromosome, (TransSetDimensionReduced + 1) * sizeof(int));
    cudaMemcpy(chromosome, NewOne.chromosome, (TransSetDimensionReduced + 1) * sizeof(int), cudaMemcpyHostToDevice);
    /*std::cout << "以下为NewOne.chromosome数据验证显示：" << endl;
    for (int i = 0; i < elementsPerRow; i++) cout << NewOne.chromosome[i] << " ";
    cout << endl;*/

    for (int i = 0; i < (TransSetDimensionReduced + 1); i++) SupportItem[i] = 0;
    double* d_SupportItem;
    cudaStatus = cudaMalloc(&d_SupportItem, (TransSetDimensionReduced + 1) * sizeof(double));
    cudaMemcpy(d_SupportItem, SupportItem, (TransSetDimensionReduced + 1) * sizeof(double), cudaMemcpyHostToDevice);

    int threadsPerBlock = 512;
    int blockNum = (TransNumReduced + threadsPerBlock - 1) / threadsPerBlock;
    clock_t tic = clock();
    getSupportItemCudaKernel << < blockNum, threadsPerBlock >> > (d_SupportItem, chromosome, NewOne.number, d_TransSetReducedRAM, TransNumReduced, TransSetDimensionReduced);
    cudaDeviceSynchronize();
    //clock_t toc = clock();  double duration = (double)(toc - tic) / CLOCKS_PER_SEC; cout << "getSupportItemCuda duration(s): " << duration << endl << endl;

    cudaMemcpy(SupportItem, d_SupportItem, (TransSetDimensionReduced + 1) * sizeof(double), cudaMemcpyDeviceToHost);
    /*
    cout << "以下为SupportItem数据验证显示：" << endl;
    for (int i = 0; i < elementsPerRow; i++) cout << SupportItem[i] << " ";
    cout << endl;*/
    
    SupportItem[0] = 0;
    for (int i = 1; i <= TransSetDimensionReduced; i++)
    {
        SupportItem[i] = SupportItem[i] / TransNum;
        if (SupportItem[i] >= SupportThreshold)  SupportItem[0]++;
    }

    cudaFree(d_SupportItem);
    cudaFree(chromosome);
}
//=====================================================================================================================================================
void getSupportItem(MFI NewOne, double* SupportItem)
{
    double* SupportItem_temp = new double[TransSetDimensionReduced + 1];

    for (int i = 1; i <= TransSetDimensionReduced; i++) SupportItem[i] = 0;
    clock_t tic = clock();
    for (int TransID = 0; TransID < TransNumReduced; TransID++)
    {
        int find = 0;
        for (int i = 1; i <= TransSetDimensionReduced; i++) SupportItem_temp[i] = 0;

        for (int i = 1; i <= TransSetReducedRAM[TransID][0]; i++)
        {
            if (NewOne.chromosome[TransSetReducedRAM[TransID][i]] > 0) find++;
            SupportItem_temp[TransSetReducedRAM[TransID][i]] = 1;
        }
        if (find == NewOne.number)
        {
            for (int i = 1; i <= TransSetDimensionReduced; i++) if (SupportItem_temp[i] > 0) SupportItem[i]++;
        }
    }
    //clock_t toc = clock();  double duration = (double)(toc - tic) / CLOCKS_PER_SEC; cout << "getSupportItem duration(s): " << duration << endl;

    SupportItem[0] = 0;
    for (int i = 1; i <= TransSetDimensionReduced; i++)
    {
        SupportItem[i] = SupportItem[i] / TransNum;
        if (SupportItem[i] >= SupportThreshold)  SupportItem[0]++;
    }

    delete[] SupportItem_temp;
}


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

void ExpandingOperation(MFI NewOne)
{
    nodesNumList[0]++;
    nodesNumList[NewOne.root]++;
    /*
    cout << NewOne.root << "->";
    for (int i = 1;i <= TransSetDimensionReduced;i++) cout << NewOne.chromosome[i] << " ";
    cout << endl;*/

    double* SupportItem = new double[TransSetDimensionReduced + 1];
    //getSupportItem(NewOne, SupportItem);
    getSupportItemCuda(NewOne, SupportItem);

    if (int(SupportItem[0]) == NewOne.number)
    {
        /*
        #pragma omp atomic
        MaximalPopulationSize++;
        MaximalPopulation[MaximalPopulationSize - 1] = NewOne;*/

        MaximalPopulationMat[NewOne.root][0].number++;
        MaximalPopulationMat[NewOne.root][MaximalPopulationMat[NewOne.root][0].number] = NewOne;

        /*
        cout << NewOne.root << " -> [ " << NewOne.chromosome[0] << ": ";
        for (int i = 1; i <= TransSetDimensionReduced; i++) cout << NewOne.chromosome[i] << " ";
        cout << "]" << endl;*/
    }
    else
    {
        //for (int i = NewOne.progress + 1; i <= TransSetDimensionReduced; i++)//Big-endian mode 
        for (int i = 0; i <= NewOne.progress - 1; i++)//little-endian mode
        {
            if ((SupportItem[i] >= SupportThreshold) && (NewOne.chromosome[i] == 0))
            {
                MFI SuperOne = NewOne;
                SuperOne.chromosome = new int[TransSetDimensionReduced + 1];
                SuperOne.chromosome[0] = NewOne.chromosome[0] + 1;
                for (int j = 1; j <= TransSetDimensionReduced; j++) SuperOne.chromosome[j] = NewOne.chromosome[j];
                SuperOne.chromosome[i] = 1;
                SuperOne.number = SuperOne.number + 1;
                SuperOne.support = SupportItem[i];
                SuperOne.progress = i;

                ExpandingOperation(SuperOne);
            }
        }
        delete[] NewOne.chromosome;
    }

    delete[] SupportItem;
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
    int CPUphysicalCores, CPUlogicalCores;
    GetCPUCoreInfo(CPUphysicalCores, CPUlogicalCores);
    cout << "CPU: 物理核心数：" << CPUphysicalCores << ", 逻辑核心数（超线程数）：" << CPUlogicalCores << endl;
    cout << "=====================================================================================================" << endl;

    clock_t tic, toc;
    tic = clock();
    double CPUTimePre;
    double CPUTime;

    CString TransSet = _T("..\\TransactionSets\\chess.txt"); SupportThreshold = 0.95;
    //CString TransSet = _T("..\\TransactionSets\\connect.txt"); SupportThreshold = 0.965;
    //CString TransSet = _T("..\\TransactionSets\\mushroom.txt"); SupportThreshold = 0.52;
    //CString TransSet = _T("..\\TransactionSets\\T10I4D100K.txt"); SupportThreshold = 0.0225;
    //CString TransSet = _T("..\\TransactionSets\\retail.txt"); SupportThreshold = 0.00125;

    //CString TransSet = _T("..\\TransactionSets\\accidents.txt"); SupportThreshold = 0.5;
    //CString TransSet = _T("..\\TransactionSets\\pumsb_star.txt"); SupportThreshold = 0.275;
    //CString TransSet = _T("..\\TransactionSets\\pumsb.txt"); SupportThreshold = 0.8;
    //CString TransSet = _T("..\\TransactionSets\\T40I10D100K.txt"); SupportThreshold = 0.025;
    //CString TransSet = _T("..\\TransactionSets\\kosarak.txt"); SupportThreshold = 0.0024;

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
    for (int i = 0; i <= MaxItemID; i++) cout << Support1D[i] << " ";
    cout << endl;
    //=====================================================================================================================================================
    TransSetDimensionReduced = 0;//获取Support1DReduced长度，支持度归一化，
    for (int i = 0; i <= MaxItemID; i++)
    {
        Support1D[i] = Support1D[i] / TransNum;
        if (Support1D[i] >= SupportThreshold) TransSetDimensionReduced++;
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
    for (int i = 1; i <= MaxItemID; i++)
    {
        if (Support1D[i] >= SupportThreshold)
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
    for (int i = 0; i <= TransSetDimensionReduced; i++) cout << Support1DReduced[i] << " ";
    cout << endl << "Support1DReducedItemIndex: ";
    for (int i = 0; i <= TransSetDimensionReduced; i++) cout << Support1DReducedItemIndex[i] << " ";
    cout << endl << "Support1DReducedItemIndexReverse: ";
    for (int i = 0; i <= MaxItemID; i++) cout << Support1DReducedItemIndexReverse[i] << " ";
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
            if ((Support1D[transaction[i]] >= SupportThreshold) && (IsRepeat == 0))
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
    toc = clock();
    CPUTimePre = (double)(toc - tic) / CLOCKS_PER_SEC;
    //=====================================================================================================================================================
    get_d_TransSetReducedRAM();
    //=====================================================================================================================================================
    MaximalPopulation = new MFI[TransNumReduced + 1];
    MaximalPopulationMat = new MFI * [TransSetDimensionReduced + 1];
    nodesNumList = new int[TransSetDimensionReduced + 1];
    for (int i = 0; i <= TransSetDimensionReduced; i++) nodesNumList[i] = 0;

    cout << "MFIs:" << endl;
    tic = clock();

    //#  pragma omp parallel for
        //for (int i = 1; i <= TransSetDimensionReduced; i++)//正文
    parallel_for(1, TransSetDimensionReduced + 1, [](int i)
        {
            MFI NewOne;
            NewOne.chromosome = new int[TransSetDimensionReduced + 1];
            NewOne.chromosome[0] = 1;
            for (int j = 1; j <= TransSetDimensionReduced; j++) NewOne.chromosome[j] = 0;
            NewOne.chromosome[i] = 1;
            NewOne.number = 1;
            NewOne.support = Support1DReduced[i];
            NewOne.progress = i;
            NewOne.root = i;

            MaximalPopulationMat[i] = new MFI[TransNumReduced + 1];
            MaximalPopulationMat[i][0].number = 0;

            ExpandingOperation(NewOne);
        }
    );

    toc = clock();
    CPUTime = (double)(toc - tic) / CLOCKS_PER_SEC;

    //=====================================================================================================================================================
    for (int i = 1; i <= TransSetDimensionReduced; i++)//二维MFI整理到一维
    {
        if (MaximalPopulationMat[i][0].number == 0) continue;
        for (int j = 1; j <= MaximalPopulationMat[i][0].number; j++)
        {
            MaximalPopulation[MaximalPopulationSize] = MaximalPopulationMat[i][j];
            MaximalPopulationSize++;
        }
    }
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
    outfile2 << "nodesNum: " << nodesNumList[0] << "   ==>>（ "; for (int i = 1; i < TransSetDimensionReduced; i++) outfile2 << nodesNumList[i] << "  "; outfile2 << nodesNumList[TransSetDimensionReduced] << " ）" << endl;

    outfile2 << endl;
    outfile2 << "MaximalPopulationSize: " << MaximalPopulationSize << endl;
    outfile2 << "OutputResult: " << CStringA(OutputResult) << endl;
    outfile2 << "CPUTimePre: " << CPUTimePre << "s" << endl;
    outfile2 << "CPUTime: " << CPUTime << "s" << endl;
    outfile2 << endl;
    outfile2 << endl;


    for (int i = 0; i < MaximalPopulationSize; i++)
    {
        outfile2 << i + 1 << ": " << MaximalPopulation[i].number << " { ";
        for (int j = 1; j <= MaximalPopulation[i].number; j++)
        {
            if (MinItemID == 0) MaximalPopulation[i].ItemSets[j] = MaximalPopulation[i].ItemSets[j] - 1;
            if (j < MaximalPopulation[i].number) outfile2 << MaximalPopulation[i].ItemSets[j] << " ";
            else outfile2 << MaximalPopulation[i].ItemSets[j];
        }
        outfile2 << " }     support: " << MaximalPopulation[i].support << "     times: " << MaximalPopulation[i].times << "     { ";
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
    cout << "nodesNum: " << nodesNumList[0] << "   ==>>（ "; for (int i = 1; i < TransSetDimensionReduced; i++) cout << nodesNumList[i] << "  "; cout << nodesNumList[TransSetDimensionReduced] << " ）" << endl;

    cout << endl;
    cout << "MaximalPopulationSize: " << MaximalPopulationSize << endl;
    cout << "OutputResult: " << CStringA(OutputResult) << endl;
    cout << "CPUTimePre: " << CPUTimePre << "s" << endl;
    cout << "CPUTime: " << CPUTime << "s" << endl;
    cout << endl;
    cout << endl;

    for (int i = 0; i < MaximalPopulationSize; i++)
    {
        cout << i + 1 << ": " << MaximalPopulation[i].number << " { ";
        for (int j = 1; j <= MaximalPopulation[i].number; j++)
        {
            if (MinItemID == 0) MaximalPopulation[i].ItemSets[j] = MaximalPopulation[i].ItemSets[j] - 1;
            if (j < MaximalPopulation[i].number) cout << MaximalPopulation[i].ItemSets[j] << " ";
            else cout << MaximalPopulation[i].ItemSets[j];
        }
        cout << " }     support: " << MaximalPopulation[i].support << "     times: " << MaximalPopulation[i].times << "     { ";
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


