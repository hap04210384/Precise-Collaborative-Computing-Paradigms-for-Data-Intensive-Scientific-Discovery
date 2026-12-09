function [MaximalGroup,GroupSize]=ExpandingOperation_bitmap(NewOne,mask,BM,SupportThreshold,Support1DReducedLength,TransactionsNum,TransNumReduced)
% Bitmap version of ExpandingOperation.
% mask: 1 x BitmapWords uint64, AND of the bitmaps of all items in NewOne.
% Support of extension item i = popcount(mask & BM(i,:)) / TransactionsNum.
% Optimized: no full SupportItem vector, 16-bit popcount LUT, count-based tests.

persistent pop16
if isempty(pop16)
    pop16 = uint8(sum(dec2bin(0:65535)=='1',2)); % 65536 x 1 popcount LUT
end
% float support comparison (unified with all other cases): cnt/TransactionsNum >= SupportThreshold

% rows = items not yet in the candidate; candidate items are all frequent
rows=find(~NewOne.chromosome);
FrequentNum=Support1DReducedLength-numel(rows);
cnt=[];
if~isempty(rows)
    T=bitand(BM(rows,:),mask(ones(numel(rows),1),:));   % rows x BitmapWords uint64
    B16=typecast(T(:).','uint16');                       % 4 x numel(T) uint16 stream
    P=pop16(uint32(B16)+1);                             % popcount of every 16-bit half
    E=sum(reshape(P,4,[]),1);                           % <=64 per element
    E2=reshape(E,size(T));                              % rows x BitmapWords uint8
    cnt=sum(uint32(E2),2);                              % popcount per row (uint32)
    FrequentNum=FrequentNum+nnz(double(cnt)/TransactionsNum>=SupportThreshold);
end

GroupSize=0;
MaximalGroup(1)=NewOne;
if FrequentNum==NewOne.number
    GroupSize=GroupSize+1;
else
    inv=zeros(1,Support1DReducedLength);
    inv(rows)=1:numel(rows);
    ext=rows(rows>NewOne.progress);
    for k=1:numel(ext)
        i=ext(k);
        ci=inv(i);
        if double(cnt(ci))/TransactionsNum>=SupportThreshold
            SuperOne=NewOne;
            SuperOne.chromosome(i)=1;
            SuperOne.number=SuperOne.number+1;
            SuperOne.support=double(cnt(ci))/TransactionsNum;
            SuperOne.progress=i;
            maskChild=bitand(mask,BM(i,:));
            GroupSizeNest=0;
            [MaximalGroupNest,GroupSizeNest]=ExpandingOperation_bitmap(SuperOne,maskChild,BM,SupportThreshold,Support1DReducedLength,TransactionsNum,TransNumReduced);
            if GroupSizeNest>0
                MaximalGroup(GroupSize+1:GroupSize+GroupSizeNest)=MaximalGroupNest(1:GroupSizeNest);
                GroupSize=GroupSize+GroupSizeNest;
            end
        end
    end
end
