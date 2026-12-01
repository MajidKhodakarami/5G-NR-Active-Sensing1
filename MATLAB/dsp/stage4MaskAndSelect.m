% Create the full slot-by-symbol downlink eligibility mask.
% Keep the time grid intact for Doppler processing and derive the selected-symbol baseline.
function [MxRefZ,MxEchoZ,MxRefSelected,MxEchoSelected,zeroRows,validRows,dlSymbolMask,eligibleBeforeColumnMask]= ...
    stage4MaskAndSelect(MxRef,MxEcho,selectedSymbol,manualZeroRows, ...
    zeroNonDLRows,zeroSSBRows,manualZeroCols)
    [nSlots,nSyms,~]=size(MxRef);
    assert(nSlots==40 && nSyms==14,'Unexpected NR TDD grid size');
    gridType=zeros(nSlots,nSyms);                                    % Classify slot-symbol positions by TDD type.
    for slot=0:nSlots-1                                              % Iterate over each slot.
        phase=mod(slot,10);                                          % Find the slot position within the repeating 5 ms TDD pattern.
        if phase<=6
            gridType(slot+1,:)=2;                                    % Mark a full downlink slot.
            gridType(slot+1,1)=1;                                    % Mark the first symbol as a downlink synchronization type.
        elseif phase==7
            gridType(slot+1,1:6)=2;                                  % Keep the first six downlink symbols of the special slot.
            gridType(slot+1,1)=1;                                    % Mark the first symbol as a downlink synchronization type.
            gridType(slot+1,7:10)=4;                                 % Mark four guard symbols in the special slot.
            gridType(slot+1,11:14)=3;                                % Mark four uplink symbols in the special slot.
        else
            gridType(slot+1,:)=3;                                    % Mark a full uplink slot.
        end
    end

    % Identify eligible downlink positions and apply exclusions.
    % The full mask preserves the original slot-symbol geometry.
    gridType(1,5:8)=5;                                               % Mark the four SSB symbols as eligible downlink observations.
    isDl=(gridType==1 | gridType==2 | gridType==5);                  % Boolean eligibility of downlink symbols.
    zeroRows=unique(manualZeroRows(:)).';                            % Deduplicate and orient the manually excluded slot indices.
    assert(all(zeroRows>=1 & zeroRows<=nSlots & ...                  % Reject incompatible inputs or dimensions.
        zeroRows==floor(zeroRows)), ...
        'manualZeroRows must use integer slot indices 1..40');
    if zeroNonDLRows
        zeroRows=union(zeroRows,find(~isDl(:,selectedSymbol)).');    % Add rows whose selected baseline symbol is not downlink.
    end
    if zeroSSBRows
        zeroRows=union(zeroRows,find(any(gridType==5,2)).');         % Optionally exclude the row containing the SSB.
    end
    dlSymbolMask=isDl;                                               % Boolean eligibility of downlink symbols.
    dlSymbolMask(zeroRows,:)=false;                                  % Exclude entire selected slot rows.
    eligibleBeforeColumnMask=dlSymbolMask;                           % Retain a mask before manual column exclusions.
    dlSymbolMask(:,manualZeroCols)=false;                            % Exclude specified symbol columns without compacting time.
    assert(any(dlSymbolMask(:)),'No eligible downlink symbols after masking');

    % Prepare masked arrays and the selected-symbol branch.
    % The legacy FFT and full-grid processing receive consistent eligible rows.
    validRows=find(dlSymbolMask(:,selectedSymbol)).';                % Eligible slot indices for the legacy baseline.
    assert(~isempty(validRows), ...                                  % Reject incompatible inputs or dimensions.
        'Selected legacy symbol has no eligible slots; change selectedSymbol');
    MxRefZ=MxRef; MxEchoZ=MxEcho;                                    % Copy both grids before applying the eligibility mask.
    MxRefZ(repmat(~dlSymbolMask,1,1,size(MxRef,3)))=0;               % Expand the logical exclusion mask across the sample dimension.
    MxEchoZ(repmat(~dlSymbolMask,1,1,size(MxEcho,3)))=0;             % Expand the logical exclusion mask across the sample dimension.
    MxRefSelected=reshape(MxRefZ(:,selectedSymbol,:),nSlots,size(MxRef,3));              % Extract the selected symbol across all slot rows.
    MxEchoSelected=reshape(MxEchoZ(:,selectedSymbol,:),nSlots,size(MxEcho,3));           % Extract its paired surveillance observations.
end
