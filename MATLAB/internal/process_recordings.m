% Build the detection-only PSS bank.
% The stream state machine uses these references to locate complete 20 ms CPIs.
pssTemplate=cell(1,3);                                               % Store one template for each PSS identity.
for id2=0:2                                                          % Iterate over each PSS identity.
    templateName=sprintf('pss_nid2_%d_%d.fc32',id2,Nfft);            % Format the text using the supplied values.
    templatePath=fullfile(dataDir,templateName);                     % Construct a platform-independent file path.
    if ~isfile(templatePath),templatePath=fullfile(rootDir,templateName);end
    pssTemplate{id2+1}=readPssTemplateFC32(templatePath,Nfft);
end

% Rotate references across the configured frequency hypotheses.
% Only the detection templates are rotated; the sensing IQ remains unchanged.
pssBank=cell(3,numel(pssFrequencyHz));                               % Bank indexed by identity and frequency hypothesis.
pssLocalTime=(0:Nfft-1).';                                           % Create one time coordinate per template sample.
for id2=0:2                                                          % Iterate over each PSS identity.
    for k=1:numel(pssFrequencyHz)
        phasor=exp(1j*2*pi*pssFrequencyHz(k)*pssLocalTime/Fs);       % Rotate the reference template for the current frequency hypothesis.
        pssBank{id2+1,k}=single(double(pssTemplate{id2+1}).*phasor); % Store the rotated template in its identity/frequency cell.
    end
end
fprintf('PSS bank ready: 3 NID2 x %d frequency hypotheses = %d templates.\n', ...
    numel(pssFrequencyHz),numel(pssBank));
fprintf('Detection frequencies (kHz): %s\n',mat2str(pssFrequencyHz/1e3));

% Validate and open both synchronized recordings.
% Equal lengths and consistent FC32 encoding are required by the paired reader.
assert(isfile(fileRef),'Missing CH0 file: %s',fileRef);              % Reject incompatible inputs or dimensions.
infoRef=dir(fileRef);
assert(mod(infoRef.bytes,8)==0,'Bad CH0 .fc32 length');
assert(isfile(fileEcho),'Missing CH1 file: %s',fileEcho);            % Reject incompatible inputs or dimensions.
infoEcho=dir(fileEcho);
assert(infoRef.bytes==infoEcho.bytes,'CH0/CH1 recording lengths differ');
inputSamples=infoRef.bytes/8;
assert(inputSamples>=cpiSamples+pssOffsetFromFrameStart, ...         % Reject incompatible inputs or dimensions.
    'Input recordings too short to extract a synchronized 20-ms CPI');
fprintf('Input files: %d complex samples/channel (%.3f ms at %.2f MS/s).\n', ...
    inputSamples,1e3*inputSamples/Fs,Fs/1e6);
f0=fopen(fileRef,'rb','ieee-le'); assert(f0>=0,'Cannot open CH0');   % Open the file using the requested access and byte order.
f1=fopen(fileEcho,'rb','ieee-le');                                   % Open the file using the requested access and byte order.
if f1<0
    fclose(f0);
    error('Cannot open CH1');
end
filesCleanup=onCleanup(@()closeDualFiles(f0,f1));                    % Keep files closed when the cleanup object is released.

% Allocate circular storage and initialize tracking state.
% Absolute sample counters connect chunk writes, PSS searches and CPI reads.
ringRef=complex(zeros(ringCapacity,1,'single'));                     % Preallocate a zero-filled complex array.
ringEcho=complex(zeros(ringCapacity,1,'single'));                    % Preallocate a zero-filled complex array.
totalSamplesRead=0;                                                  % Count all samples received, including overwritten samples.
state='ACQUIRE';                                                     % Begin in acquisition mode without a locked PSS identity.
nextAcqCheckAt=initialSearchSamples;                                 % Next sample count at which acquisition is attempted.
pssID2=NaN;                                                          % Detected PSS identity, initially unknown.
pssFrequencyIndex=NaN;                                               % Index into the PSS frequency hypothesis list.
nextExpectedPSS=NaN;                                                 % Predicted absolute sample of the next PSS.
missedPSS=0;                                                         % Count consecutive failed tracking detections.
frameCount=0;                                                        % Count completed sensing intervals.
latestResult=[];                                                     % Hold the most recent processed CPI output.
comparisonResult=[]; comparisonMetricsHistory=table(); comparisonTruthHistory=table();   % Initialize an empty table for later result rows.
comparisonLatestRef=[]; comparisonLatestEcho=[];
resultHistory=struct('frameNumber',{},'pssSample',{}, ...            % Group related values into named structure fields.
    'frameStart',{},'frameEnd',{},'samplesToNextCPI',{}, ...
    'processingSec',{},'NID2',{},'pssFrequencyHz',{}, ...
    'cpiDirectPathCoefficients',{},'globalDirectCoherence',{}, ...
    'nEligibleDLSymbols',{},'cpiDpcGatePassed',{});
pssHistory=struct('pssSample',{},'predictedSample',{}, ...           % Group related values into named structure fields.
    'timingErrorSamples',{},'metric',{},'peakToMedian',{}, ...
    'NID2',{},'pssFrequencyHz',{},'detected',{});

fprintf('Read %.1f ms chunks; two-CPI ring: %d samples/CH (%.1f MiB total).\n', ...
    1e3*chunkSamples/Fs,ringCapacity, ...
    2*ringCapacity*8/(1024^2));

% Read paired chunks until the file or frame limit is reached.
% This offline loop serializes reading, synchronization and CPI processing.
while frameCount<maxSensingFrames                                    % Continue until the stated termination condition is reached.
    a=fread(f0,[2 chunkSamples],'single=>single');                   % Read up to one chunk of interleaved I/Q floats from CH0.
    take=size(a,2);                                                  % Read the requested array dimension.
    if take==0,break;end                                             % Stop reading when the reference recording reaches EOF.
    ch0=complex(a(1,:).',a(2,:).');                                  % Build a complex column from the interleaved reference I and Q rows.
    b=fread(f1,[2 chunkSamples],'single=>single');                   % Read the paired CH1 chunk using the same requested length.
    assert(size(a,2)==size(b,2),'CH0/CH1 chunks differ in sample count');
    ch1=complex(b(1,:).',b(2,:).');                                  % Build the paired complex surveillance column.

    % Map incoming sample positions into circular storage.
    % Both channels share indices so their relative timing is preserved.
    nextAbs=(totalSamplesRead+1):(totalSamplesRead+take);            % Compute absolute coordinates for the new chunk.
    ix=mod(nextAbs-1,ringCapacity)+1;                                % Wrap absolute sample indices into one-based ring indices.
    ringRef(ix)=ch0;                                                 % Write reference samples at the wrapped storage indices.
    ringEcho(ix)=ch1;                                                % Write surveillance samples at exactly the same indices.
    totalSamplesRead=totalSamplesRead+take;                          % Count all samples received, including overwritten samples.
    earliest=max(1,totalSamplesRead-ringCapacity+1);                 % Determine the oldest absolute sample still retained in the ring.

    % Acquire the strongest valid PSS across the template bank.
    % A successful detection initializes the identity, expected arrival and pending CPI.
    if strcmp(state,'ACQUIRE') && totalSamplesRead>=nextAcqCheckAt
        scanEnd=totalSamplesRead;
        scanStart=max(earliest,scanEnd-initialSearchSamples+1);
        if scanEnd-scanStart+1>=initialSearchSamples
            raw=ringGet(ringRef,scanStart,scanEnd-scanStart+1, ...
                totalSamplesRead,ringCapacity);
            [local,foundID,foundFreqIndex,metric,ratio,found]=detectBestPSSBank( ...
                raw,pssBank,minPssMetric,minPssPeakToMedian);
            if found
                pssAbsolute=scanStart+local-1;                       % Convert the bank-local match position to an absolute sample index.
                pssID2=foundID;                                      % Detected PSS identity, initially unknown.
                pssFrequencyIndex=foundFreqIndex;                    % Index into the PSS frequency hypothesis list.
                nextExpectedPSS=pssAbsolute+cpiSamples;              % Predict the next PSS using the 20 ms period.
                missedPSS=0;                                         % Count consecutive failed tracking detections.
                state='TRACK';                                       % Switch to narrow-window tracking after successful acquisition.
                pssHistory(end+1)=struct('pssSample',pssAbsolute, ...                    % Append a record of the newly acquired timing anchor.
                    'predictedSample',NaN,'timingErrorSamples',NaN, ...
                    'metric',metric,'peakToMedian',ratio, ...
                    'NID2',pssID2,'pssFrequencyHz',pssFrequencyHz(pssFrequencyIndex), ...
                    'detected',true);
                pendingPSS=pssAbsolute;                              % Hold the PSS anchor awaiting complete CPI samples.
                fprintf('ACQUIRED: PSS NID2=%d, template frequency %+g kHz, metric %.3f.\n', ...
                    pssID2,pssFrequencyHz(pssFrequencyIndex)/1e3,metric);
                pssPeakIndex=pssAbsolute;
                frameStart=pssPeakIndex-pssOffsetFromFrameStart;     % First absolute sample of the PSS-aligned CPI.
                fprintf('PSS index = %d\n',pssPeakIndex);
                fprintf('Frame start = %d\n',frameStart);
            else
                nextAcqCheckAt=totalSamplesRead+chunkSamples;        % Schedule the next acquisition attempt after more input arrives.
            end
        else
            nextAcqCheckAt=totalSamplesRead+chunkSamples;            % Schedule the next acquisition attempt after more input arrives.
        end
    end

    % Extract and process a complete pending CPI.
    % Finish this anchor before accepting another PSS to avoid overwriting it.
    if strcmp(state,'TRACK') && isfinite(pendingPSS)
        frameStart=pendingPSS-pssOffsetFromFrameStart;               % First absolute sample of the PSS-aligned CPI.
        frameEnd=frameStart+cpiSamples-1;                            % Last inclusive sample of the CPI.
        if frameStart<earliest
            fprintf('CPI missed: frame start %d already outside ring.\n',frameStart);
            pendingPSS=NaN;                                          % Clear the pending CPI anchor so it cannot be processed twice.
        elseif frameStart<1
            pendingPSS=NaN;                                          % Clear the pending CPI anchor so it cannot be processed twice.
        elseif frameEnd+L<=totalSamplesRead
            refCPI=ringGet(ringRef,frameStart,cpiSamples+L, ...
                totalSamplesRead,ringCapacity);
            echoCPI=ringGet(ringEcho,frameStart,cpiSamples+L, ...
                totalSamplesRead,ringCapacity);
            ticFrame=tic;                                            % Start a timer for this processing operation.
            latestResult=processCPIStages(refCPI,echoCPI, ...        % Hold the most recent processed CPI output.
                Nfft,longCP,shortCP,numSlots,symsPerSlot,maxStored, ...
                selectedSymbol,manualZeroRows,manualZeroCols,zeroNonDLRows,zeroSSBRows, ...
                removeStaticClutter,rangeWindow,occupiedBandwidthHz, ...
                cancelDirectPath,directPathLags,minDirectPathCoherence, ...
                nDopplerFFT,dopplerWindow,enableDopplerClean, ...
                dopplerCleanIterations,dopplerCleanGain, ...
                dopplerCleanMinPeakToMedian,cleanBeamFwhmHz, ...
                removeCP,L,rangeMaxLag,Fs);
            latestResult.frameStart=frameStart;                      % Hold the most recent processed CPI output.
            latestResult.frameEnd=frameEnd;                          % Hold the most recent processed CPI output.
            latestResult.processingMode=processingMode;              % Hold the most recent processed CPI output.
            elapsed=toc(ticFrame);                                   % Measure elapsed wall-clock time in seconds.
            frameCount=frameCount+1;                                 % Advance the completed-CPI counter only after DSP returns.
            resultHistory(frameCount)=struct('frameNumber',frameCount, ...               % Store the current CPI timing and cancellation diagnostics.
                'pssSample',pendingPSS,'frameStart',frameStart, ...
                'frameEnd',frameEnd,'samplesToNextCPI',NaN, ...
                'processingSec',elapsed,'NID2',pssID2, ...
                'pssFrequencyHz',pssFrequencyHz(pssFrequencyIndex), ...
                'cpiDirectPathCoefficients',latestResult.cpiDirectPathCoefficients, ...
                'globalDirectCoherence',latestResult.globalDirectCoherence, ...
                'nEligibleDLSymbols',latestResult.nDirectEligible, ...
                'cpiDpcGatePassed',latestResult.cpiDpcGatePassed);
            if frameCount>=2
                resultHistory(frameCount-1).samplesToNextCPI= ...
                    frameStart-resultHistory(frameCount-1).frameStart;
            end
            fprintf('CPI %d: raw samples [%d,%d], sensing %.4f s.\n', ...
                frameCount,frameStart,frameEnd,elapsed);
            if runComparisons
                comparisonLatestRef=refCPI; comparisonLatestEcho=echoCPI;                % Retain the synchronized IQ pair for shared-CPI evaluation.
                if comparisonEveryCPI
                    comparisonResult=runSensingComparisons(latestResult,refCPI,echoCPI,cmpOpts,frameCount);
                    comparisonMetricsHistory=appendComparisonTable(comparisonMetricsHistory,comparisonResult.metrics);           % Append the current per-method metric rows.
                    comparisonTruthHistory=appendComparisonTable(comparisonTruthHistory,comparisonResult.truthMetrics);          % Append the current optional truth-association rows.
                end
            end
            pendingPSS=NaN;                                          % Clear the pending CPI anchor so it cannot be processed twice.
        end
    end

    % Track the next PSS near its predicted arrival.
    % Update the frame anchor on success or return to acquisition after repeated misses.
    if strcmp(state,'TRACK')
        while totalSamplesRead>=ceil(nextExpectedPSS+ ...            % Continue until the stated termination condition is reached.
                trackSearchRadiusSamples+Nfft-1)
            predicted=nextExpectedPSS;                               % Predicted absolute sample of the next PSS.
            lo=floor(predicted-trackSearchRadiusSamples);
            hi=ceil(predicted+trackSearchRadiusSamples)+Nfft-1;
            if lo<earliest
                found=false; newPSS=round(predicted); metric=NaN; ratio=NaN;
                foundFreqIndex=pssFrequencyIndex;
            else
                raw=ringGet(ringRef,lo,hi-lo+1, ...
                    totalSamplesRead,ringCapacity);
                [local,foundFreqIndex,metric,ratio,found]=detectPSSBankForID( ...
                    raw,pssBank(pssID2+1,:), ...
                    minPssMetric,minPssPeakToMedian);
                newPSS=lo+local-1;                                   % Convert the tracking-window match to an absolute sample index.
            end
            pssHistory(end+1)=struct('pssSample',newPSS, ...         % Append the detection and timing diagnostics to the history.
                'predictedSample',predicted, ...
                'timingErrorSamples',newPSS-predicted, ...
                'metric',metric,'peakToMedian',ratio, ...
                'NID2',pssID2,'pssFrequencyHz',pssFrequencyHz(foundFreqIndex), ...
                'detected',found);
            if found
                missedPSS=0;                                         % Count consecutive failed tracking detections.
                pssFrequencyIndex=foundFreqIndex;                    % Index into the PSS frequency hypothesis list.
                pendingPSS=newPSS;                                   % Hold the PSS anchor awaiting complete CPI samples.
                nextExpectedPSS=newPSS+cpiSamples;                   % Predict the next PSS from the newly detected absolute anchor.
                pssPeakIndex=newPSS;
                frameStart=pssPeakIndex-pssOffsetFromFrameStart;     % First absolute sample of the PSS-aligned CPI.
                fprintf('PSS TRACK: frequency hypothesis %+g kHz, prediction error %+d samples.\n', ...
                    pssFrequencyHz(pssFrequencyIndex)/1e3,round(newPSS-predicted));
                fprintf('PSS index = %d\n',pssPeakIndex);
                fprintf('Frame start = %d\n',frameStart);
            else
                missedPSS=missedPSS+1;                               % Count consecutive failed tracking detections.
                nextExpectedPSS=predicted+cpiSamples;                % Advance the prediction by one CPI after a missed detection.
                fprintf('PSS MISS near sample %.0f (%d consecutive).\n', ...
                    predicted,missedPSS);
                if missedPSS>=maxMissedPSS
                    state='ACQUIRE';                                 % Begin in acquisition mode without a locked PSS identity.
                    pendingPSS=NaN;                                  % Clear the pending CPI anchor so it cannot be processed twice.
                    nextAcqCheckAt=totalSamplesRead+initialSearchSamples;                % Schedule the next acquisition attempt after more input arrives.
                    fprintf('PSS lock lost; return to acquisition.\n');
                    break;
                end
            end
        end
    end

end
