% Compare the FFT baseline and two D-CLEAN iteration budgets.
% All methods use the same CPI, axes and evaluation settings to produce comparable metrics.
function out=runSensingComparisons(r,ref,echo,o,cpi)
    fprintf('\nMethod comparison: CPI %d (%d DL / %d baseline).\n',cpi,r.nRDObservations,r.nValidSelectedSlots);
    assert(all(ismember(o.methods,{'M1','M2','M3'})),'Unknown comparison method');
    assert(numel(unique(o.methods))==numel(o.methods),'Duplicate method IDs');
    assert(numel(o.comparisonCleanIterations)==2 && all(o.comparisonCleanIterations>=0) && all(mod(o.comparisonCleanIterations,1)==0),'Use two nonnegative integer D-CLEAN budgets');
    assert(ismember(lower(o.waveformPSF),{'tapered','overlap'}));    % Reject incompatible inputs or dimensions.
    assert(~isempty(o.methods));                                     % Reject incompatible inputs or dimensions.
    assert(o.nDopplerFFT>=40 && mod(o.nDopplerFFT,2)==0,'Use even nDopplerFFT >=40 for comparison grids');
    ref=ref(:); echo=echo(:);
    nr=o.rangeMaxLag+1;
    active=r.symbolActiveMask(:); t=r.symbolTimes_s(:);
    nvalid=r.nValidSelectedSlots; f=r.dopplerHz(:); range=r.rangeAxis_m(:).';
    nfftCorr=2^nextpow2(2*(o.Nfft+o.longCP)+max(r.L,o.rangeMaxLag)-1);                   % Choose a power-of-two FFT length to cover the required support.
    ticShared=tic;                                                   % Start a timer for this processing operation.
    echoResidual=double(echo);                                       % Convert to double precision for numerical operations.
    if o.cancelDirectPath && r.cpiDpcGatePassed
        echoResidual=cmpApplyProjection(ref,echo,o.directPathLags,r.cpiDirectPathCoefficients);
    end
    sharedResidualSec=toc(ticShared);                                % Measure elapsed wall-clock time in seconds.
    z=tic;                                                           % Start a timer for this processing operation.
    C=cmpLinearGrid(r,ref,echoResidual,o,nfftCorr,false,r.dlSymbolMask);
    rangeSec=toc(z);                                                 % Measure elapsed wall-clock time in seconds.
    z=tic;                                                           % Start a timer for this processing operation.
    d=stage7AllSymbolDoppler(C,t,active,nvalid,o.nDopplerFFT,o.dopplerWindow,o.removeStaticClutter);
    columnFFTSec=toc(z);                                             % Measure elapsed wall-clock time in seconds.
    M1=d.RangeDopplerTapered;
    diffRel=norm(M1-r.RangeDopplerTapered,'fro')/max(norm(r.RangeDopplerTapered,'fro'),eps);
    if diffRel>2e-5
        warning('Benchmark M1 differs from original main result (relative Frobenius error %.3g).',diffRel);  % Report the exceptional condition.
    end
    w=d.w;
    maps=cell(numel(o.methods),1); times=nan(numel(o.methods),1);    % Initialize unavailable values as NaN.
    names=cell(numel(o.methods),1); components=cell(numel(o.methods),1);                 % Allocate cells for values that may have different sizes.
    waveformResponse=[]; cleanCounts=cell(numel(o.methods),1); budgets=zeros(numel(o.methods),1);            % Preallocate a zero-filled array of the required size.

    % Run the selected estimators on the common correlation grid.
    % The FFT map and its CLEAN extensions share the same axes and normalization.
    for k=1:numel(o.methods)
        id=o.methods{k}; z=tic;
        switch id                                                    % Select the requested processing or display option.
            case 'M1'
                A=M1;
                names{k}='FFT baseline';
                components{k}='Single range branch + column FFT';
                times(k)=rangeSec+columnFFTSec;
            case {'M2','M3'}
                local=o;
                local.cleanIterations=o.comparisonCleanIterations(1+strcmp(id,'M3'));
                budgets(k)=local.cleanIterations;
                waveformResponse=cmpDiagonalResponse(r,ref,local,nfftCorr);
                [A,cleanCounts{k}]=cmpWaveformClean(d,waveformResponse,local);
                names{k}=sprintf('D-CLEAN (Imax=%d)',local.cleanIterations);
                components{k}='M1 + measured diagonal PSF + CLEAN';
                times(k)=rangeSec+columnFFTSec+toc(z);
        end
        assert(isequal(size(A),[numel(f) nr]),'Benchmark map size mismatch');
        maps{k}=A;
        fprintf('  %s %-42s %.3f s\n',id,names{k},times(k));
    end

    % Evaluate all maps at a shared FFT-derived reference and anchor.
    % Metrics and publication plots retain meaningful amplitude differences between estimators.
    commonPeak=max(abs(M1(:))); commonPeak=max(commonPeak,eps);      % Common magnitude reference from the FFT baseline.
    [anchorR,anchorF]=cmpSelectAnchor(M1,range,f,o);
    [metrics,detMaps,truthMetrics]=cmpMetrics(maps,o.methods,names,times,components,range,f,anchorR,anchorF,commonPeak,o,cpi);
    idealGain=cmpIdealIntegrationGain(r,ref,w,o);
    [~,anchorIndex]=min(abs(range-anchorR));                         % Return the smallest value and its index along the specified axis.
    deltaF=abs(f(2)-f(1));
    lo=max(f(1),anchorF-deltaF);hi=min(f(end),anchorF+deltaF);
    refinedDopplerHz=anchorF;
    if hi>lo
        c0=w.*d.cD(:,anchorIndex);
        refinedDopplerHz=fminbnd(@(nu)-abs(sum(c0.*exp(-1j*2*pi*nu*t))).^2,lo,hi);       % Generate a complex exponential with the specified phase.
    end
    refinedVelocity_mps=299792458*refinedDopplerHz/(2*o.carrierHz);
    out=struct('methods',{o.methods},'names',{names},'maps',{maps}, ...                  % Group related values into named structure fields.
        'rangeAxis_m',range,'dopplerHz',f,'commonPeak',commonPeak, ...
        'anchorRange_m',anchorR,'anchorDopplerHz',anchorF, ...
        'M1RefinedDoppler_Hz',refinedDopplerHz,'M1RefinedVelocity_mps',refinedVelocity_mps,'metrics',metrics, ...
        'truthMetrics',truthMetrics,'detectionMaps',{detMaps}, ...
        'idealIntegrationGain_dB',idealGain,'waveformResponse',waveformResponse, ...
        'cleanCounts',{cleanCounts},'cleanBudgets',budgets,'M1RelativeConsistencyError',diffRel, ...
        'rangeSec',rangeSec,'columnFFTSec',columnFFTSec,'sharedResidualSec',sharedResidualSec, ...
        'cpiNumber',cpi,'options',o);
    fprintf('  Common evaluation target: %.2f m, %.3f Hz. M1 consistency error %.3g.\n',anchorR,anchorF,diffRel);
    fprintf('  M1 local off-grid Doppler refinement: %.4f Hz (%.4f m/s).\n',refinedDopplerHz,refinedVelocity_mps);
    fprintf('  Ideal untapered energy/Hann integration gain at selected range: %.3f dB.\n',interp1(range,idealGain,anchorR,'nearest'));
end

% Subtract the shared leakage projection from continuous surveillance IQ.
% The benchmark uses the same coefficients as the receiver.
function y=cmpApplyProjection(ref,y,lags,h)
    y=double(y(:)); ref=double(ref(:)); lags=lags(:); h=double(h(:));                    % Convert to double precision for numerical operations.
    prediction=complex(zeros(size(y)));                              % Preallocate a zero-filled complex array.
    for k=1:numel(lags)
        lag=lags(k); n=min(numel(ref),numel(y)-lag);
        if n>0,prediction(lag+(1:n))=prediction(lag+(1:n))+h(k).*ref(1:n);end
    end
    y=y-prediction;
end

% Reconstruct the benchmark linear correlation grid.
% The common FFT and CLEAN methods consume the same observations.
function C=cmpLinearGrid(r,ref,echo,o,nfft,forceRemoveCP,mask)
    [ns,nj]=size(mask); nr=o.rangeMaxLag+1;
    C=complex(zeros(ns,nj,nr,'single'));                             % Preallocate a zero-filled complex array.
    for s=1:ns
        for j=1:nj
            if ~mask(s,j),continue;end                               % Skip this item when the stated condition holds.
            start=r.startIndices(s,j); n=r.refLengths(s,j); ext=r.L;
            if forceRemoveCP
                if ~r.removeCP,start=start+double(r.CPLengths(s,j));end
                n=o.Nfft;ext=0;
            end
            x=double(ref(start:start+n-1));                          % Convert to double precision for numerical operations.
            y=double(echo(start:start+n+ext-1));                     % Convert to double precision for numerical operations.
            [H,X]=cmpRangeTaper(x,nfft,o);
            c=ifft(fft(y,nfft).*conj(X).*H);                         % Inverse FFT converts the spectral product to delay samples.
            C(s,j,:)=reshape(single(c(1:nr)),1,1,[]);
        end
    end
end

% Estimate ideal energy-based coherent integration gain.
% This diagnostic compares full-grid and selected-symbol weights under white noise.
function gain=cmpIdealIntegrationGain(r,ref,w,o)
    oo=o;oo.waveformPSF='overlap';
    E=real(cmpDiagonalResponse(r,ref,oo,1));
    [ns,nj]=size(r.dlSymbolMask); idx=(0:ns-1)*nj+o.selectedSymbol;
    q=2*pi*(0:ns-1)'/(ns-1);
    switch lower(o.dopplerWindow)                                    % Select the requested processing or display option.
        case 'hann',wb=0.5-0.5*cos(q);
        case 'blackman',wb=0.42-0.5*cos(q)+0.08*cos(2*q);
        otherwise,wb=ones(ns,1);
    end
    mask=false(ns,1);mask(r.validRows)=true;wb(~mask)=0;             % Initialize a logical mask with all entries false.
    allS=abs(sum(w.*E,1)).^2./max(sum(abs(w).^2.*E,1),eps);
    baseS=abs(sum(wb.*E(idx,:),1)).^2./max(sum(abs(wb).^2.*E(idx,:),1),eps);
    gain=10*log10(max(allS,eps)./max(baseS,eps));                    % Convert a power ratio to decibels.
    gain(baseS<=eps | allS<=eps)=NaN;
end

% Find the baseline maximum within a common search region.
% The selected range-Doppler coordinate anchors all method metrics.
function [ar,af]=cmpSelectAnchor(A,range,f,o)
    good=(f>=o.searchDoppler(1)&f<=o.searchDoppler(2)) & ...
        (range>=o.searchRange(1)&range<=o.searchRange(2));
    if ~isempty(o.targetRange),good=good & abs(range-o.targetRange)<=o.peakRange;end
    if ~isempty(o.targetDoppler),good=good & abs(f-o.targetDoppler)<=o.peakDoppler;end
    assert(any(good(:)),'Empty benchmark target search region');
    z=abs(A);z(~good|~isfinite(z))=-Inf;                             % Select entries that are neither NaN nor infinite.
    [v,k]=max(z(:));assert(isfinite(v),'No valid benchmark target'); % Return the largest value and its index along the specified axis.
    [i,j]=ind2sub(size(A),k);ar=range(j);af=f(i);                    % Convert a linear peak index to row and column coordinates.
end

% Measure estimator peaks, sidelobes and optional detections.
% Return common-reference results and truth-association records to the evaluator.
function [T,detMaps,truthT]=cmpMetrics(maps,ids,names,times,components,range,f,ar,af,ref,o,cpi)
    n=numel(maps); detMaps=cell(n,1); truthT=table();                % Allocate cells for values that may have different sizes.
    targetMask=abs(f-af)<=o.peakDoppler & abs(range-ar)<=o.peakRange;
    bg=abs(f-af)<=o.backgroundDoppler & abs(range-ar)<=o.backgroundRange;
    bg=bg & ~(abs(f-af)<=o.guardDoppler & abs(range-ar)<=o.guardRange);
    if ~isempty(o.truth)
        assert(size(o.truth,2)==2 && all(isfinite(o.truth(:))),'Truth must be Nx2 [range m, Doppler Hz]');
        for q=1:size(o.truth,1)
            bg=bg & ~(abs(f-o.truth(q,2))<=o.guardDoppler & abs(range-o.truth(q,1))<=o.guardRange);
        end
    end
    values=nan(n,13);                                                % Initialize unavailable values as NaN.
    for k=1:n
        A=maps{k}; power=abs(A).^2;
        zz=power;zz(~targetMask|~isfinite(zz))=-Inf;                 % Select entries that are neither NaN nor infinite.
        [pk,p]=max(zz(:));                                           % Return the largest value and its index along the specified axis.
        if isfinite(pk)
            [i,j]=ind2sub(size(A),p);                                % Convert a linear peak index to row and column coordinates.
            v=299792458*f(i)/(2*o.carrierHz);
            b=power(bg & isfinite(power));                           % Select entries that are neither NaN nor infinite.
            if isempty(b),pnfr=NaN;else,pnfr=10*log10(max(pk,eps)/max(median(b),eps));end
            [rpslr,rislr]=cmpCutMetrics(power(i,:),range,range(j),o.mainlobeRange,pk);
            [fpslr,fislr]=cmpCutMetrics(power(:,j),f,f(i),o.mainlobeDoppler,pk);
            values(k,1:9)=[range(j),f(i),v,20*log10(max(sqrt(pk),eps)/ref),pnfr,rpslr,rislr,fpslr,fislr];
            values(k,10)=cmpFwhm(power(i,:),range,j);
            values(k,11)=cmpFwhm(power(:,j),f,i);
        end
        if o.enableCFAR
            [det,valid]=cmpCACFAR(power,o.cfarGuard,o.cfarTraining,o.cfarPfa,o.cfarMinTrainingFraction);
            detMaps{k}=det;
            if any(valid(targetMask)),values(k,12)=nnz(det & targetMask)>0;end
            if ~isempty(o.noiseOnlyROI)
                roi=o.noiseOnlyROI;assert(numel(roi)==4,'noiseOnlyROI must have four entries');
                q=(range>=roi(1)&range<=roi(2)) & (f>=roi(3)&f<=roi(4)) & valid;
                if any(q(:)),values(k,13)=nnz(det&q)/nnz(q);end
            end
            if ~isempty(o.truth)
                rows=cmpTruthRows(det,valid,power,range,f,o,cpi,ids{k});
                truthT=appendComparisonTable(truthT,rows);
            end
        else
            detMaps{k}=false(size(A));
        end
    end
    T=table(repmat(cpi,n,1),ids(:),names(:),values(:,1),values(:,2),values(:,3), ...
        values(:,4),values(:,5),values(:,6),values(:,7),values(:,8),values(:,9), ...
        values(:,10),values(:,11),values(:,12),values(:,13),times(:),components(:), ...
        'VariableNames',{'CPI','Method','Description','PeakRange_m','PeakDoppler_Hz', ...
        'PeakVelocity_mps','Peak_dB_common','PNFR_dB','RangePSLR_dB','RangeISLR_dB', ...
        'DopplerPSLR_dB','DopplerISLR_dB','RangeFWHM_m','DopplerFWHM_Hz', ...
        'CFARAnchorDetected','EmpiricalNoiseROICellPfa','EstimatorTime_s','TimingScope'});
end

% Measure sidelobe peak and integrated power outside a fixed mainlobe.
% The comparison metrics use these cut-based quantities for each estimator.
function [pslr,islr]=cmpCutMetrics(p,x,center,halfwidth,peak)
    p=p(:);x=x(:); main=abs(x-center)<=halfwidth & isfinite(p);      % Select entries that are neither NaN nor infinite.
    side=~main & isfinite(p);                                        % Select entries that are neither NaN nor infinite.
    if ~any(side)||~any(main),pslr=NaN;islr=NaN;return;end           % Return early when the result is already determined.
    pslr=10*log10(max(peak,eps)/max(max(p(side)),eps));              % Convert a power ratio to decibels.
    islr=10*log10(max(sum(p(side)),eps)/max(sum(p(main)),eps));      % Convert a power ratio to decibels.
end

% Locate half-power crossings around a peak.
% Interpolate the crossings to report a physical mainlobe width.
function width=cmpFwhm(p,x,k)
    p=p(:);x=x(:);width=NaN;
    if ~isfinite(p(k))||p(k)<=0,return;end                           % Return early when the result is already determined.
    half=p(k)/2;lo=k;hi=k;
    while lo>1 && isfinite(p(lo-1)) && p(lo-1)>half,lo=lo-1;end      % Continue until the stated termination condition is reached.
    while hi<numel(p) && isfinite(p(hi+1)) && p(hi+1)>half,hi=hi+1;end                   % Continue until the stated termination condition is reached.
    if lo==1||hi==numel(p)||~isfinite(p(lo-1))||~isfinite(p(hi+1)),return;end            % Return early when the result is already determined.
    a=x(lo-1)+(x(lo)-x(lo-1))*(half-p(lo-1))/max(p(lo)-p(lo-1),eps);
    b=x(hi)+(x(hi+1)-x(hi))*(p(hi)-half)/max(p(hi)-p(hi+1),eps);
    width=b-a;
end

% Associate detected peaks with known target windows.
% Return detection-conditioned errors without treating misses as zero error.
function T=cmpTruthRows(det,valid,power,range,f,o,cpi,id)
    nt=size(o.truth,1); detected=false(nt,1); evaluable=false(nt,1); er=nan(nt,1); ef=er;                    % Initialize unavailable values as NaN.
    avail=det;
    for j=1:nt
        tr=o.truth(j,1);tf=o.truth(j,2);
        near=abs(range-tr)<=o.truthRangeTolerance & abs(f-tf)<=o.truthDopplerTolerance;
        evaluable(j)=any(valid(near));
        cand=avail & near; z=power;z(~cand)=-Inf;
        [pk,k]=max(z(:));                                            % Return the largest value and its index along the specified axis.
        if ~isfinite(pk),continue;end                                % Skip this item when the stated condition holds.
        [a,b]=ind2sub(size(det),k);detected(j)=true;er(j)=range(b)-tr;ef(j)=f(a)-tf;     % Convert a linear peak index to row and column coordinates.
        avail=avail & ~(abs(range-range(b))<=o.mainlobeRange & abs(f-f(a))<=o.mainlobeDoppler);
    end
    ev=299792458*ef/(2*o.carrierHz);
    T=table(repmat(cpi,nt,1),repmat({id},nt,1),(1:nt).',o.truth(:,1),o.truth(:,2),evaluable,detected,er,ef,ev, ...
        'VariableNames',{'CPI','Method','Target','TruthRange_m','TruthDoppler_Hz','CFARAvailable','Detected','RangeError_m','DopplerError_Hz','VelocityError_mps'});
end
