% Extract each OFDM observation using its physical CP length.
% Return valid lengths and sample indices to masking, cancellation and range correlation.
function [MxRef,MxEcho,CPLengths,startIndices,refLengths]=stage3SegmentSymbols( ...
    refFrame,echoFrame,Nfft,longCP,shortCP,numSlots,symsPerSlot,maxStored,removeCP,L)
    MxRef=complex(zeros(numSlots,symsPerSlot,maxStored,'single'));   % Reference observations indexed by slot, symbol and sample.
    MxEcho=complex(zeros(numSlots,symsPerSlot,maxStored+L,'single'));                    % Surveillance observations including optional extension.
    CPLengths=zeros(numSlots,symsPerSlot,'uint16');                  % Actual CP length for each grid position.
    startIndices=zeros(numSlots,symsPerSlot);                        % Physical first-sample indices for each observation.
    refLengths=zeros(numSlots,symsPerSlot);                          % Valid reference lengths, excluding storage padding.
    ptr=1;                                                           % Begin at the first one-based sample of the synchronized CPI.
    for slot=1:numSlots                                              % Iterate over each slot.
        for sym=1:symsPerSlot                                        % Iterate over each symbol.
            cp=shortCP;                                              % Use the short CP for noninitial symbols in each slot.
            if sym==1,cp=longCP;end                                  % Use the long CP at the first symbol of a slot.
            actual=Nfft+cp;
            first=ptr+double(removeCP)*cp;                           % Skip CP samples only when CP removal is selected.
            nr=actual-double(removeCP)*cp;                           % Determine the physical reference observation length.
            assert(first+nr+L-1<=numel(echoFrame),'Missing surveillance extension');
            MxRef(slot,sym,1:nr)=reshape(refFrame(first:first+nr-1),1,1,[]);             % Store valid reference samples left-aligned; leave trailing padding zero.
            MxEcho(slot,sym,1:nr+L)=reshape(echoFrame(first:first+nr+L-1),1,1,[]);       % Store the surveillance window plus its physical extension.
            CPLengths(slot,sym)=cp;                                  % Record the CP length for later timing diagnostics.
            startIndices(slot,sym)=first;                            % Record the actual start for DPC and response modelling.
            refLengths(slot,sym)=nr;                                 % Record valid length so storage padding never enters correlation.
            ptr=ptr+actual;                                          % Advance by the physical symbol length, not extension.
        end
    end
    assert(ptr-1+L==numel(refFrame),'Incorrect CP symbol segmentation');
end
