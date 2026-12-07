# -*- coding: utf-8 -*-
# Case1 (Python serial) — bitmap-optimized version.
# Support counting is done by popcount over vertical bitmaps (Python big-int bitsets)
# instead of scanning every transaction list. Mining logic identical to main.py.
import sys
import time

sys.setrecursionlimit(100000)

class MFI:
    def __init__(self):
        self.chromosome = []
        self.number = 0
        self.support = 0.0
        self.progress = 0
        self.times = 0.0
        self.ItemSets = []
        self.ItemSetsStr = []
        self.root = 0

MaximalPopulationMat = []
MaximalPopulationSize = 0
MaximalPopulation = []

MaxItemID = MinItemID = TransLengthMax = TransLengthMin = 0
TransLengthMean = 0.0
TransSetReducedRAM = []
SupportThreshold = 0.0
TransSetDimensionReduced = TransNum = TransNumReduced = 0

# vertical bitmaps: Bitmap[j] is a Python int whose bit t = 1 iff transaction t contains item j
Bitmap = []
NodesVisited = 0

def GetTransSetSize(TransSet):
    global MaxItemID, MinItemID, TransLengthMax, TransLengthMin, TransLengthMean, TransNum
    MaxItemID = 0
    MinItemID = float('inf')
    TransNum = 0
    TransLengthMax = 0
    TransLengthMin = float('inf')
    TransLengthMean = 0.0
    with open(TransSet, 'r') as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            items = line.split()
            for item_str in items:
                item = int(item_str)
                if item < MinItemID:
                    MinItemID = item
                if item > MaxItemID:
                    MaxItemID = item
            trans_len = len(items)
            if trans_len < TransLengthMin:
                TransLengthMin = trans_len
            if trans_len > TransLengthMax:
                TransLengthMax = trans_len
            TransLengthMean += trans_len
            TransNum += 1
    if MinItemID == 0:
        MaxItemID += 1
    if TransNum > 0:
        TransLengthMean /= TransNum
    print(f"TransNum: {TransNum}")

def BuildBitmaps():
    """Vertical bitmaps over reduced transactions, built with bytearrays then converted to int."""
    global Bitmap
    d = TransSetDimensionReduced
    n = TransNumReduced
    nb = (n + 7) // 8
    bm_bytes = [bytearray(nb) for _ in range(d + 1)]
    for t in range(n):
        row = TransSetReducedRAM[t]
        byte_idx = t >> 3
        mask = 1 << (t & 7)
        for k in range(1, row[0] + 1):
            bm_bytes[row[k]][byte_idx] |= mask
    Bitmap = [0] * (d + 1)
    for j in range(1, d + 1):
        Bitmap[j] = int.from_bytes(bm_bytes[j], 'little')
    bm_bytes = None

def ExpandingOperation(NewOne, mask):
    global MaximalPopulationMat, TransSetDimensionReduced, TransNum, SupportThreshold, NodesVisited
    NodesVisited += 1
    d = TransSetDimensionReduced
    TNum = TransNum
    thr = SupportThreshold
    bm = Bitmap
    chromosome = NewOne.chromosome
    progress = NewOne.progress
    number = NewOne.number

    FrequentNum = number  # all items already in the chromosome are frequent
    extensions = []
    for i in range(1, d + 1):
        if chromosome[i] == 0:
            c = (mask & bm[i]).bit_count()
            if c / TNum >= thr:
                FrequentNum += 1
                if i > progress:
                    extensions.append((i, c))

    if FrequentNum == number:
        MaximalPopulationMat[NewOne.root][0].number += 1
        idx = MaximalPopulationMat[NewOne.root][0].number
        MaximalPopulationMat[NewOne.root][idx] = NewOne
    else:
        for (i, c) in extensions:
            SuperOne = MFI()
            SuperOne.chromosome = chromosome.copy()
            SuperOne.chromosome[i] = 1
            SuperOne.number = number + 1
            SuperOne.support = c / TNum
            SuperOne.progress = i
            SuperOne.root = NewOne.root
            ExpandingOperation(SuperOne, mask & bm[i])

def main():
    global MaxItemID, MinItemID, TransLengthMax, TransLengthMin, TransLengthMean
    global TransSetReducedRAM, SupportThreshold, TransSetDimensionReduced
    global TransNum, TransNumReduced, MaximalPopulation, MaximalPopulationMat
    global MaximalPopulationSize, NodesVisited

    tic = time.time()
    CPUTimePre = 0.0
    CPUTime = 0.0

    if len(sys.argv) > 2:
        TransSet = sys.argv[1]
        SupportThreshold = float(sys.argv[2])
    else:
        TransSet = "chess.txt"; SupportThreshold = 0.95

    ItemStrIndex = "ItemIndex.txt"
    OutputResult = f"bitmap-python-{TransSet}-{SupportThreshold}=Result.txt"

    GetTransSetSize(TransSet)

    Support1D = [0.0] * (MaxItemID + 1)
    with open(TransSet, 'r') as infile:
        for line in infile:
            line = line.strip()
            if not line:
                continue
            transaction = []
            for item_str in line.split():
                item = int(item_str)
                if MinItemID == 0:
                    item += 1
                transaction.append(item)
            seen = set()
            for item in transaction:
                if item not in seen:
                    seen.add(item)
                    Support1D[item] += 1.0

    TransSetDimensionReduced = 0
    for i in range(MaxItemID + 1):
        Support1D[i] /= TransNum
        if Support1D[i] >= SupportThreshold:
            TransSetDimensionReduced += 1
    if TransSetDimensionReduced == 0:
        print("\nTransSetDimensionReduced == 0, no result!")
        return
    print(f"TransSetDimensionReduced: {TransSetDimensionReduced}")

    Support1DReduced = [0.0] * (TransSetDimensionReduced + 1)
    Support1DReducedItemIndex = [0] * (TransSetDimensionReduced + 1)
    Support1DReducedItemIndexReverse = [0.0] * (MaxItemID + 1)
    j = 0
    ItemSupportMin = 1.0
    ItemSupportMax = 0.0
    TransSetDimension = 0
    for i in range(1, MaxItemID + 1):
        if Support1D[i] >= SupportThreshold:
            j += 1
            Support1DReduced[j] = Support1D[i]
            Support1DReducedItemIndex[j] = i
            Support1DReducedItemIndexReverse[i] = j
        if 0 < Support1D[i] < ItemSupportMin:
            ItemSupportMin = Support1D[i]
        if Support1D[i] > ItemSupportMax:
            ItemSupportMax = Support1D[i]
        if Support1D[i] > 0:
            TransSetDimension += 1

    TransSetReduced = "TransSetReduced.txt"
    TransNumReduced = 0
    TransLengthMaxReduced = 0
    TransLengthMinReduced = float('inf')
    TransLengthMeanReduced = 0.0

    with open(TransSet, 'r') as infile2, open(TransSetReduced, 'w') as outfile:
        for line in infile2:
            line = line.strip()
            if not line:
                continue
            transaction = []
            for item_str in line.split():
                item = int(item_str)
                if MinItemID == 0:
                    item += 1
                transaction.append(item)
            output_items = []
            seen = set()
            for item in transaction:
                if item in seen:
                    continue
                seen.add(item)
                if Support1D[item] >= SupportThreshold:
                    output_items.append(str(int(Support1DReducedItemIndexReverse[item])))
                    TransLengthMeanReduced += 1
            if output_items:
                outfile.write(" ".join(output_items) + "\n")
                TransNumReduced += 1
                lt = len(output_items)
                if lt < TransLengthMinReduced:
                    TransLengthMinReduced = lt
                if lt > TransLengthMaxReduced:
                    TransLengthMaxReduced = lt

    if TransNumReduced > 0:
        TransLengthMeanReduced /= TransNumReduced

    TransSetSizeReductionRate = TransNumReduced * TransLengthMeanReduced / (TransNum * TransLengthMean)
    DimensionReductionRate = TransSetDimensionReduced / TransSetDimension

    TransSetReducedRAM = []
    with open(TransSetReduced, 'r') as infile3:
        for line in infile3:
            line = line.strip()
            if not line:
                continue
            items = line.split()
            transaction = [len(items)] + [int(item) for item in items]
            TransSetReducedRAM.append(transaction)

    print(f"\nTransNumReduced: {TransNumReduced}")
    print(f"TransLengthMeanReduced: {TransLengthMeanReduced}\n")

    toc = time.time()
    CPUTimePre = toc - tic

    MaximalPopulation = [MFI() for _ in range(TransNumReduced + 1)]
    MaximalPopulationMat = [None] * (TransSetDimensionReduced + 1)

    tic = time.time()
    BuildBitmaps()  # bitmap construction is part of the bitmap algorithm's setup, timed in mining phase
    for i in range(1, TransSetDimensionReduced + 1):
        NewOne = MFI()
        NewOne.chromosome = [0] * (TransSetDimensionReduced + 1)
        NewOne.chromosome[i] = 1
        NewOne.number = 1
        NewOne.support = Support1DReduced[i]
        NewOne.progress = i
        NewOne.root = i
        MaximalPopulationMat[i] = [MFI() for _ in range(TransNumReduced + 1)]
        MaximalPopulationMat[i][0].number = 0
        ExpandingOperation(NewOne, Bitmap[i])
    toc = time.time()
    CPUTime = toc - tic

    for i in range(1, TransSetDimensionReduced + 1):
        if MaximalPopulationMat[i][0].number == 0:
            continue
        for j in range(1, MaximalPopulationMat[i][0].number + 1):
            MaximalPopulation[MaximalPopulationSize] = MaximalPopulationMat[i][j]
            MaximalPopulationSize += 1

    # decode + sort + output (same as original)
    ItemID = [0] * (MaxItemID + 1)
    ItemCode = [''] * (MaxItemID + 1)
    ItemStr = [''] * (MaxItemID + 1)
    with open(ItemStrIndex, 'r') as infile4:
        for i in range(1, MaxItemID + 1):
            try:
                parts = infile4.readline().strip().split()
                if len(parts) >= 3:
                    ItemID[i] = int(parts[0])
                    ItemCode[i] = parts[1]
                    ItemStr[i] = parts[2]
            except Exception:
                pass

    for i in range(MaximalPopulationSize):
        MaximalPopulation[i].ItemSets = [0] * (TransSetDimensionReduced + 1)
        MaximalPopulation[i].ItemSetsStr = [''] * (TransSetDimensionReduced + 1)
        TransLength = 0
        for j in range(1, TransSetDimensionReduced + 1):
            if MaximalPopulation[i].chromosome[j] != 0:
                TransLength += 1
                item_idx = Support1DReducedItemIndex[j]
                MaximalPopulation[i].ItemSets[TransLength] = item_idx
                if item_idx < len(ItemStr):
                    MaximalPopulation[i].ItemSetsStr[TransLength] = ItemStr[item_idx]
        MaximalPopulation[i].times = int(MaximalPopulation[i].support * TransNum + 0.5)

    for i in range(MaximalPopulationSize - 1):
        for j in range(MaximalPopulationSize - i - 1):
            if MaximalPopulation[j].support < MaximalPopulation[j + 1].support:
                MaximalPopulation[j], MaximalPopulation[j + 1] = MaximalPopulation[j + 1], MaximalPopulation[j]

    with open(OutputResult, 'w') as outfile2:
        outfile2.write(f"TransSet: {TransSet}\n")
        outfile2.write(f"ItemStrIndex: {ItemStrIndex}\n\n")
        outfile2.write(f"MinItemID: {MinItemID}\nMaxItemID: {MaxItemID}\nTransNum: {TransNum}\n")
        outfile2.write(f"TransSetDimension: {TransSetDimension}\n")
        outfile2.write(f"SupportThreshold: {SupportThreshold}\n\n")
        outfile2.write(f"TransNumReduced: {TransNumReduced}\n")
        outfile2.write(f"TransSetDimensionReduced: {TransSetDimensionReduced}\n")
        outfile2.write(f"TransSetSizeReductionRate: {TransSetSizeReductionRate}\n")
        outfile2.write(f"DimensionReductionRate: {DimensionReductionRate}\n")
        outfile2.write(f"MaximalPopulationSize: {MaximalPopulationSize}\n")
        outfile2.write(f"NodesVisited: {NodesVisited}\n")
        outfile2.write(f"CPUTimePre: {CPUTimePre}s\n")
        outfile2.write(f"CPUTime: {CPUTime}s\n")
        outfile2.write(f"totalCPUTime: {CPUTimePre + CPUTime}s\n")
        for i in range(MaximalPopulationSize):
            vals = []
            for jj in range(1, MaximalPopulation[i].number + 1):
                v = MaximalPopulation[i].ItemSets[jj]
                if MinItemID == 0:
                    v -= 1
                vals.append(str(v))
            outfile2.write(f"{i + 1}: {MaximalPopulation[i].number} {{ {' '.join(vals)} }}\n")

    print("\n//====== summary ======")
    print(f"TransSet: {TransSet}")
    print(f"SupportThreshold: {SupportThreshold}")
    print(f"MaximalPopulationSize: {MaximalPopulationSize}")
    print(f"NodesVisited: {NodesVisited}")
    print(f"CPUTimePre: {CPUTimePre}s")
    print(f"CPUTime: {CPUTime}s")
    print(f"totalCPUTime: {CPUTimePre + CPUTime}s")
    return 0

if __name__ == "__main__":
    main()
