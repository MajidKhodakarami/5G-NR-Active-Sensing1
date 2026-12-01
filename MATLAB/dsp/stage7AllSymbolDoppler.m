% Prepare masked slow-time observations and Doppler weights.
% The weighted full grid enters the column FFT; the same geometry is reused by D-CLEAN.
function doppler=stage7AllSymbolDoppler(MxCorr,symbolTimes_s, ...
    symbolActiveMask,legacyValidCount,nDopplerFFT,dopplerWindow,removeStaticClutter)
    t=symbolTimes_s(:);
    active=logical(symbolActiveMask(:));                             % Convert the observation flags to logical values.
    assert(numel(t)==560 && numel(active)==560 && all(diff(t)>0) && any(active));        % Reject incompatible inputs or dimensions.
    if size(MxCorr,1)==40 && size(MxCorr,2)==14
        grid=double(MxCorr);                                         % Convert to double precision for numerical operations.
    else
        assert(size(MxCorr,1)==560);                                 % Reject incompatible inputs or dimensions.
        grid=permute(reshape(double(MxCorr),14,40,[]),[2 1 3]);      % Reshape and reorder axes to match the required grid.
    end
    ag=reshape(active,14,40).';                                      % Restore the Boolean eligibility mask to slot-by-symbol ordering.
    grid=grid.*ag;                                                   % Zero ineligible observations by implicit expansion.
    if removeStaticClutter
        grid=grid-ag.*(sum(sum(grid,1),2)/nnz(ag));                  % Subtract only the mean of eligible observations.
    end

    % Construct the centered Doppler grid and slow-time taper.
    % All symbol columns share the slot-rate frequency grid.
    FsSlow=2000;                                                     % Slot repetition rate in hertz.
    dopplerHz=((0:nDopplerFFT-1)-floor(nDopplerFFT/2))*(FsSlow/nDopplerFFT);             % Centered Doppler frequency axis in hertz.
    u=(t-t(1))/max(t(end)-t(1),eps);                                 % Normalize physical timestamps over the full CPI for slow-time tapering.
    switch lower(dopplerWindow)                                      % Select the requested processing or display option.
        case 'hann'
            w=0.5-0.5*cos(2*pi*u);                                   % Apply a Hann window using true symbol timestamps.
        case 'blackman'
            w=0.42-0.5*cos(2*pi*u)+0.08*cos(4*pi*u);                 % Apply a Blackman window using true symbol timestamps.
        case 'none'
            w=ones(size(t));                                         % Apply rectangular slow-time weighting before masking.
        otherwise
            error('dopplerWindow must be hann, blackman or none');
    end
    w(~active)=0;                                                    % Give excluded time positions exactly zero weight.
    assert(sum(w)>0,'No usable downlink Doppler observations');

    % Match coherent gain to the selected-symbol comparison.
    % Pass the weighted full grid and metadata to the FFT and CLEAN stages.
    w=w*(legacyValidCount/sum(w));                                   % Match coherent gain to the selected-symbol branch.
    wRect=double(active)*(legacyValidCount/nnz(active));             % Normalize the untapered active-observation weights.
    cD=reshape(permute(grid,[2 1 3]),560,[]);                        % Flatten the native grid into chronological observation-by-range rows.
    wg=reshape(w,14,40).'; wrg=reshape(wRect,14,40).';               % Restore tapered and rectangular weights to the native grid geometry.
    RangeDopplerRect=radarColumnFFT(wrg.*grid,t,dopplerHz);          % Transform the rectangularly weighted grid.
    RangeDopplerTapered=radarColumnFFT(wg.*grid,t,dopplerHz);        % Transform the tapered weighted grid using the same axes.
    doppler=struct('grid',grid,'cD',cD,'FsSlow',FsSlow,'tSlot',t, ...                    % Group related values into named structure fields.
        'dopplerHz',dopplerHz,'w',w, ...
        'symbolActiveMask',active,'wrapDoppler',false, ...
        'RangeDopplerRect',RangeDopplerRect, ...
        'RangeDopplerTapered',RangeDopplerTapered);
end
