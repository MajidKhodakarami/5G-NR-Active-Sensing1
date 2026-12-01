% Estimate one leakage model using eligible reference and echo samples.
% The coherence gate controls subtraction before the range-correlation stage.
function [MxEchoDPCAll,echoDPCSelected,nDirectEligible,nDirectCancelled, ...
    medianDirectCoherence,globalDirectCoherence,cpiCoefficients,gatePassed]= ...
    stage5CpiWideDirectPathLS(refFrame,echoFrame,MxEcho,startIndices, ...
    refLengths,dlSymbolMask,selectedSymbol,L,cancelDirectPath,directPathLags,minDirectPathCoherence)
    lags=directPathLags(:).';                                        % Reference delay taps used for the leakage model.
    assert(~isempty(lags) && all(lags>=0 & lags==floor(lags)));      % Reject incompatible inputs or dimensions.
    assert(minDirectPathCoherence>=0 && minDirectPathCoherence<=1);  % Reject incompatible inputs or dimensions.
    [nSlots,nSyms]=size(dlSymbolMask);
    nDirectEligible=nnz(dlSymbolMask);                               % Count the eligible downlink observations.
    G=complex(zeros(numel(lags))); b=complex(zeros(numel(lags),1));  % Allocate the complex Gram matrix and normal-equation data vector.
    xy=0; refPower=0; echoPower=0;                                   % Initialize global cross energy and reference/surveillance energies.
    symbolCoherence=nan(nSlots,nSyms);                               % Initialize per-symbol coherence diagnostics.

    % Accumulate normal equations and coherence over eligible symbols.
    % The shared coefficients are estimated from the entire CPI, not individual symbols.
    for slot=1:nSlots                                                % Iterate over each slot.
        for sym=1:nSyms                                              % Iterate over each symbol.
            if ~dlSymbolMask(slot,sym),continue;end                  % Skip a masked observation without compacting the time grid.
            first=startIndices(slot,sym); nr=refLengths(slot,sym);   % Read the physical sample interval from segmentation metadata.
            ix=(first:first+nr-1).';                                 % Build one-based indices into the continuous CPI.
            rr=double(refFrame(ix)); rr=rr(:);                       % Extract reference samples as a double-precision column.
            ee=double(echoFrame(ix)); ee=ee(:);                      % Extract surveillance samples as a double-precision column.
            A=continuousLagMatrix(refFrame,ix,lags);                 % Build the delayed reference design matrix for these physical samples.
            G=G+A'*A; b=b+A'*ee;                                     % Accumulate the LS Gram matrix and matched data vector.
            xy=xy+rr'*ee;                                            % Accumulate complex reference-echo cross energy.
            refPower=refPower+real(rr'*rr); echoPower=echoPower+real(ee'*ee);            % Accumulate total energy from both channels for the coherence gate.
            symbolCoherence(slot,sym)=abs(rr'*ee)/max(norm(rr)*norm(ee),eps);            % Calculate the local normalized complex cross-correlation magnitude.
        end
    end

    % Gate and solve the regularized batch fit.
    % The coefficients are reused across all eligible surveillance windows.
    assert(refPower>0,'No reference energy in eligible DL symbols');
    globalDirectCoherence=abs(xy)/max(sqrt(refPower*echoPower),eps); % Normalized zero-delay coherence over the entire CPI.
    gatePassed=globalDirectCoherence>=minDirectPathCoherence;        % Test whether the coherence threshold is satisfied.
    cpiCoefficients=complex(zeros(numel(lags),1));                   % One complex leakage coefficient per reference tap.
    if gatePassed
        ridge=1e-6*real(trace(G))/numel(lags);                       % Scale regularization by the mean diagonal energy.
        cpiCoefficients=(G+ridge*eye(numel(lags)))\b;                % Solve the regularized normal equations with backslash.
    end

    % Apply the fitted leakage model to physical surveillance samples.
    % The output preserves extension samples for subsequent linear correlation.
    MxEchoDPCAll=complex(zeros(size(MxEcho)));                       % Surveillance grid after shared leakage subtraction.
    for slot=1:nSlots                                                % Iterate over each slot.
        for sym=1:nSyms                                              % Iterate over each symbol.
            if ~dlSymbolMask(slot,sym),continue;end                  % Skip a masked observation without compacting the time grid.
            first=startIndices(slot,sym); nr=refLengths(slot,sym)+L; % Read the physical sample interval from segmentation metadata.
            ix=(first:first+nr-1).';                                 % Build one-based indices into the continuous CPI.
            ee=double(echoFrame(ix)); ee=ee(:);                      % Extract surveillance samples as a double-precision column.
            if gatePassed
                A=continuousLagMatrix(refFrame,ix,lags);             % Build the delayed reference design matrix for these physical samples.
                ee=ee-A*cpiCoefficients;                             % Subtract the predicted direct-path contribution.
            end
            MxEchoDPCAll(slot,sym,1:nr)=reshape(ee,1,1,[]);          % Store the corrected observation including real extension samples.
        end
    end
    echoDPCSelected=reshape(MxEchoDPCAll(:,selectedSymbol,:),nSlots,size(MxEcho,3));     % Reshape without changing the order of stored elements.
    nDirectCancelled=double(cancelDirectPath && gatePassed)*nDirectEligible;             % Count cancelled symbols only when the main branch enables DPC and passes the gate.
    medianDirectCoherence=median(symbolCoherence(dlSymbolMask));     % Median of the individual eligible-symbol coherences.
end

% Construct delayed reference columns using absolute sample positions.
% The leakage estimator uses these columns for the fit and prediction.
function A=continuousLagMatrix(refFrame,ix,lags)
    A=complex(zeros(numel(ix),numel(lags)));                         % Allocate one delayed reference column per leakage tap.
    for k=1:numel(lags)
        src=ix-lags(k);                                              % Shift each observation coordinate by the current leakage delay.
        valid=src>=1 & src<=numel(refFrame);                         % Check which delayed reference samples exist in the CPI.
        A(valid,k)=double(refFrame(src(valid)));                     % Populate valid delayed samples; unavailable samples remain zero.
    end
end
