% Transform the selected-symbol diagnostic sequence.
% Its coherent gain supplies a comparison reference for the all-symbol estimator.
function doppler=stage7DopplerFFT(MxCorr,validRows,numSlots, ...
    nDopplerFFT,dopplerWindow,removeStaticClutter)
    if removeStaticClutter
        cD=MxCorr;
        cD(validRows,:)=MxCorr(validRows,:)-mean(MxCorr(validRows,:),1);
    else
        cD=MxCorr;
    end
    FsSlow=2000;                                                     % Slot repetition rate in hertz.
    tSlot=(0:numSlots-1).'/FsSlow;
    dopplerHz=((0:nDopplerFFT-1)-floor(nDopplerFFT/2))* ...          % Centered Doppler frequency axis in hertz.
        (FsSlow/nDopplerFFT);
    RangeDopplerRect=fftshift(fft(double(cD),nDopplerFFT,1),1);      % Rectangular slow-time baseline Doppler transform.
    switch lower(dopplerWindow)                                      % Select the requested processing or display option.
        case 'hann'
            w=0.5-0.5*cos(2*pi*(0:numSlots-1)'/(numSlots-1));        % Calculate a Hann window over the original slot indices.
        case 'blackman'
            q=2*pi*(0:numSlots-1)'/(numSlots-1);                     % Map original slot indices to the Blackman angular coordinate.
            w=0.42-0.5*cos(q)+0.08*cos(2*q);
        case 'none'
            w=ones(numSlots,1);
        otherwise
            error('dopplerWindow must be hann, blackman or none');
    end
    validMask=false(numSlots,1);                                     % Initialize a logical mask with all entries false.
    validMask(validRows)=true;
    w(~validMask)=0;                                                 % Set the weights of excluded slot rows to zero.
    assert(sum(w)>0,'No valid slow-time data after windowing');
    w=w*(numel(validRows)/sum(w));                                   % Normalize the slow-time weights to the valid selected-slot count.
    RangeDopplerTapered=fftshift(fft(double(cD).*w,nDopplerFFT,1),1);                    % Weighted full-grid baseline Doppler transform.
    doppler=struct('cD',cD,'FsSlow',FsSlow,'tSlot',tSlot, ...        % Group related values into named structure fields.
        'dopplerHz',dopplerHz,'w',w, ...
        'RangeDopplerRect',RangeDopplerRect, ...
        'RangeDopplerTapered',RangeDopplerTapered);
end
