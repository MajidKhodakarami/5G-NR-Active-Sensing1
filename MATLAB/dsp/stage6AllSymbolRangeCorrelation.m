% Compute positive-lag linear correlations for eligible symbols.
% Preserve time and range coordinates for the column FFT and diagnostic branches.
function range=stage6AllSymbolRangeCorrelation(MxRef,MxEcho,MxEchoDPCAll, ...
    startIndices,refLengths,dlSymbolMask,Fs,L,rangeMaxLag, ...
    rangeWindow,occupiedBandwidthHz,cancelDirectPath)
    assert(any(strcmpi(rangeWindow,{'blackman','hann','none'})));
    assert(occupiedBandwidthHz>0 && occupiedBandwidthHz<Fs);         % Reject incompatible inputs or dimensions.
    [nSlots,nSyms]=size(dlSymbolMask);
    nObs=nSlots*nSyms;                                               % Count all time positions, including masked positions.
    nRange=rangeMaxLag+1;                                            % Include zero delay plus every positive lag up to the limit.

    % Choose the padded linear correlation transform length.
    % All symbol modes share the delay grid while retaining sufficient physical support.
    maxPhysicalSymbol=round(Fs/30e3)+round(88*Fs/30.72e6);           % Calculate the longest CP-inclusive OFDM symbol.
    nCorrFFT=2^nextpow2(2*maxPhysicalSymbol+max(L,rangeMaxLag)-1);   % Choose a common padded FFT length that prevents circular correlation aliasing.
    corrFinal=complex(zeros(nSlots,nSyms,nRange,'single'));          % Preallocate a zero-filled complex array.
    corrRect=complex(zeros(nSlots,nSyms,nRange,'single'));           % Preallocate a zero-filled complex array.
    corrHann=complex(zeros(nSlots,nSyms,nRange,'single'));           % Preallocate a zero-filled complex array.
    corrDPC=complex(zeros(nSlots,nSyms,nRange,'single'));            % Preallocate a zero-filled complex array.
    corrDPCBlackman=complex(zeros(nSlots,nSyms,nRange,'single'));    % Preallocate a zero-filled complex array.
    corrNoDPCWindowed=complex(zeros(nSlots,nSyms,nRange,'single'));  % Preallocate a zero-filled complex array.
    symbolTimes_s=zeros(nObs,1);                                     % True centre timestamp of each observation in seconds.
    symbolSlots=zeros(nObs,1);                                       % Preallocate a zero-filled array of the required size.
    symbolIndices=zeros(nObs,1);                                     % Preallocate a zero-filled array of the required size.
    symbolActiveMask=false(nObs,1);                                  % Record whether each chronological observation is eligible.

    % Build the spectral tapers on the occupied band.
    % Each observation applies reference-energy gain compensation before its inverse FFT.
    f=((-nCorrFFT/2):(nCorrFFT/2-1)).'*(Fs/nCorrFFT);                % Build the centered range-correlation FFT frequency axis.
    inside=abs(f)<=occupiedBandwidthHz/2;                            % Identify frequency bins inside the allocated subcarrier bandwidth.
    u=2*pi*f(inside)/occupiedBandwidthHz;                            % Map the allocated band to the angular taper coordinate.
    wHann=zeros(nCorrFFT,1);                                         % Preallocate a zero-filled array of the required size.
    wHann(inside)=0.5*(1+cos(u));                                    % Apply Hann coefficients within the occupied band.
    wBlackman=zeros(nCorrFFT,1);                                     % Preallocate a zero-filled array of the required size.
    wBlackman(inside)=0.42+0.5*cos(u)+0.08*cos(2*u);                 % Apply Blackman coefficients within the occupied band.
    k=0;

    % Process each observation at its original physical timestamp.
    % Masked rows remain zero; eligible observations produce the diagnostic and main range correlations.
    for slot=1:nSlots                                                % Iterate over each slot.
        for sym=1:nSyms                                              % Iterate over each symbol.
            actual=refLengths(slot,sym);                             % Read the physical reference length, excluding padding.
            k=k+1;                                                   % Advance the chronological observation index even for masked symbols.
            symbolTimes_s(k)=(startIndices(slot,sym)-1+(actual-1)/2)/Fs;                 % Compute the actual reference-window center in seconds.
            symbolSlots(k)=slot;                                     % Record the originating slot number.
            symbolIndices(k)=sym;                                    % Record the originating symbol column.
            symbolActiveMask(k)=dlSymbolMask(slot,sym);              % Copy downlink eligibility into chronological ordering.
            if dlSymbolMask(slot,sym)
                rr=double(reshape(MxRef(slot,sym,1:actual),[],1));   % Extract the physical reference window as a column.
                ee=double(reshape(MxEcho(slot,sym,1:actual+L),[],1));                    % Extract the original surveillance window including extension.
                eeDPC=double(reshape(MxEchoDPCAll(slot,sym,1:actual+L),[],1));           % Extract the leakage-model-subtracted surveillance window.
                refFFT=fft(rr,nCorrFFT);                             % Transform the valid reference samples on the padded FFT grid.
                specNoDPC=fft(ee,nCorrFFT).*conj(refFFT);            % Form the surveillance-reference cross spectrum without cancellation.
                specDPC=fft(eeDPC,nCorrFFT).*conj(refFFT);           % Form the cross spectrum using the leakage-subtracted surveillance.
                refSpec=fftshift(abs(refFFT).^2);                    % Center the reference power spectrum for taper gain correction.
                normHann=sum(refSpec)/max(sum(refSpec.*wHann),eps);  % Compensate Hann gain using the reference spectral energy.
                normBlackman=sum(refSpec)/max(sum(refSpec.*wBlackman),eps);              % Compensate Blackman gain using the reference spectral energy.
                taperH=ifftshift(wHann*normHann);                    % Return gain-corrected Hann weights in FFT order.
                taperB=ifftshift(wBlackman*normBlackman);            % Return gain-corrected Blackman weights in FFT order.
                tmp=ifft(specNoDPC,nCorrFFT);                        % Transform the spectrum back to sample coordinates.
                corrRect(slot,sym,:)=reshape(single(tmp(1:nRange)),1,1,[]);              % Store the untapered, uncancelled positive-lag correlation.
                tmp=ifft(specDPC,nCorrFFT);                          % Transform the spectrum back to sample coordinates.
                corrDPC(slot,sym,:)=reshape(single(tmp(1:nRange)),1,1,[]);               % Store the untapered cancelled positive-lag correlation.
                tmp=ifft(specDPC.*taperB,nCorrFFT);                  % Inverse FFT converts the spectral product to delay samples.
                corrDPCBlackman(slot,sym,:)=reshape(single(tmp(1:nRange)),1,1,[]);       % Store the Blackman-weighted cancelled correlation.
                specMain=specNoDPC;                                  % Use the uncancelled spectrum as the default main branch.
                if cancelDirectPath,specMain=specDPC;end             % Select the cancelled spectrum when DPC is enabled.
                tmp=ifft(specMain.*taperH,nCorrFFT);                 % Inverse FFT converts the spectral product to delay samples.
                corrHann(slot,sym,:)=reshape(single(tmp(1:nRange)),1,1,[]);              % Store the Hann-weighted diagnostic correlation.
                switch lower(rangeWindow)                            % Select the requested processing or display option.
                    case 'blackman'
                        tmp=ifft(specMain.*taperB,nCorrFFT);         % Inverse FFT converts the spectral product to delay samples.
                        tmpNoDPC=ifft(specNoDPC.*taperB,nCorrFFT);   % Inverse FFT converts the spectral product to delay samples.
                    case 'hann'
                        tmp=ifft(specMain.*taperH,nCorrFFT);         % Inverse FFT converts the spectral product to delay samples.
                        tmpNoDPC=ifft(specNoDPC.*taperH,nCorrFFT);   % Inverse FFT converts the spectral product to delay samples.
                    otherwise
                        tmp=ifft(specMain,nCorrFFT);                 % Transform the spectrum back to sample coordinates.
                        tmpNoDPC=ifft(specNoDPC,nCorrFFT);           % Transform the spectrum back to sample coordinates.
                end
                corrFinal(slot,sym,:)=reshape(single(tmp(1:nRange)),1,1,[]);             % Store the main positive-lag range correlation.
                corrNoDPCWindowed(slot,sym,:)=reshape(single(tmpNoDPC(1:nRange)),1,1,[]);                    % Store the corresponding uncancelled tapered diagnostic.
            end
        end
    end
    assert(k==nObs && nnz(symbolActiveMask)==nnz(dlSymbolMask), ...  % Reject incompatible inputs or dimensions.
        'Full-grid observation count / DL mask mismatch');
    assert(all(diff(symbolTimes_s)>0),'Symbol timestamps must increase');

    % Prepare native and chronological range-correlation arrays.
    % The Doppler transform consumes the native grid while diagnostic outputs retain row views.
    corrGrid=corrFinal;                                              % Retain the native slot-symbol-range correlation array.
    corrFinal=reshape(permute(corrFinal,[2 1 3]),nObs,nRange);       % Reshape without changing the order of stored elements.
    corrRect=reshape(permute(corrRect,[2 1 3]),nObs,nRange);         % Reshape without changing the order of stored elements.
    corrHann=reshape(permute(corrHann,[2 1 3]),nObs,nRange);         % Reshape without changing the order of stored elements.
    corrDPC=reshape(permute(corrDPC,[2 1 3]),nObs,nRange);           % Reshape without changing the order of stored elements.
    corrDPCBlackman=reshape(permute(corrDPCBlackman,[2 1 3]),nObs,nRange);               % Reshape without changing the order of stored elements.
    corrNoDPCWindowed=reshape(permute(corrNoDPCWindowed,[2 1 3]),nObs,nRange);           % Reshape without changing the order of stored elements.
    range=struct('corrGrid',corrGrid,'MxCorr',corrFinal,'MxCorrRect',corrRect, ...       % Group related values into named structure fields.
        'MxCorrHann',corrHann,'MxCorrDPC',corrDPC, ...
        'MxCorrDPCBlackman',corrDPCBlackman, ...
        'MxCorrNoDPCWindowed',corrNoDPCWindowed, ...
        'symbolTimes_s',symbolTimes_s,'symbolSlots',symbolSlots, ...
        'symbolIndices',symbolIndices,'symbolActiveMask',symbolActiveMask, ...
        'ArrRange',sum(abs(corrFinal),1), ...
        'ArrRangeRect',sum(abs(corrRect),1), ...
        'ArrRangeHann',sum(abs(corrHann),1), ...
        'ArrRangeNoDPC',sum(abs(corrRect),1), ...
        'ArrRangeDPC',sum(abs(corrDPC),1), ...
        'ArrRangeDPCBlackman',sum(abs(corrDPCBlackman),1), ...
        'rangeAxis_m',299792458*(0:rangeMaxLag)/(2*Fs));
end
