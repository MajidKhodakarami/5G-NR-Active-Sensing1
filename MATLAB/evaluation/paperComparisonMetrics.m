% Evaluate each method at fixed target or anchor windows.
% Return per-target and aggregate tables for publication exports.
function [T,S]=paperComparisonMetrics(c)
    o=c.options; r=c.rangeAxis_m(:).'; f=c.dopplerHz(:);
    truth=o.truth; known=~isempty(truth);
    if ~known
        truth=[c.anchorRange_m,c.anchorDopplerHz];
        fprintf('Paper metrics: common observed anchor only; enter simulation truth for multi-target errors.\n');
    end
    assert(size(truth,2)==2 && all(isfinite(truth(:))),'Truth must be Nx2 [m Hz]');
    nt=size(truth,1); nm=numel(c.methods);                           % Read the requested array dimension.
    dr=299792458/(4*(o.Fs/o.Nfft));
    T=table(); S=table();                                            % Initialize an empty table for later result rows.

    % Evaluate each estimator at every configured target or common anchor.
    % The output preserves comparable metric windows and separates unknown truth from errors.
    for m=1:nm
        P=abs(c.maps{m}).^2; P(~isfinite(P))=NaN;                    % Select entries that are neither NaN nor infinite.
        V=nan(nt,10);                                                % Initialize unavailable values as NaN.
        for j=1:nt
            tr=truth(j,1); tf=truth(j,2);
            other=false(size(P));                                    % Initialize a logical mask with all entries false.
            for k=1:nt
                if k==j,continue;end                                 % Skip this item when the stated condition holds.
                other=other | (abs(r-truth(k,1))<=o.guardRange & ...
                    abs(f-truth(k,2))<=o.guardDoppler);
            end
            win=abs(r-tr)<=o.peakRange & abs(f-tf)<=o.peakDoppler & ~other;
            z=P; z(~win | ~isfinite(z))=-Inf;                        % Select entries that are neither NaN nor infinite.
            [pk,idx]=max(z(:));                                      % Return the largest value and its index along the specified axis.
            if ~isfinite(pk) || pk<=0,continue;end                   % Skip this item when the stated condition holds.
            [a,b]=ind2sub(size(P),idx);                              % Convert a linear peak index to row and column coordinates.
            bg=abs(r-tr)<=o.backgroundRange & abs(f-tf)<=o.backgroundDoppler & ...
                ~(abs(r-tr)<=o.guardRange & abs(f-tf)<=o.guardDoppler) & ~other;
            v=P(bg & isfinite(P));                                   % Select entries that are neither NaN nor infinite.
            floorP=max(pk*1e-30,realmin);
            if ~isempty(v),V(j,1)=10*log10(pk/max(median(v),floorP));end
            rp=P(a,:); rp(other(a,:))=NaN;
            fp=P(:,b); fp(other(:,b))=NaN;
            [V(j,2),V(j,3)]=paperCut(fp,f,tf,o.mainlobeDoppler,pk);
            [V(j,4),V(j,5)]=paperCut(rp,r,tr,o.mainlobeRange,pk);
            ghost=false(size(P));                                    % Initialize a logical mask with all entries false.
            for g=tr+[-dr dr]
                if g>=min(r) && g<=max(r)
                    ghost=ghost | (abs(r-g)<=o.peakRange & abs(f-tf)<=o.peakDoppler);
                end
            end
            v=P(ghost & ~other & isfinite(P));                       % Select entries that are neither NaN nor infinite.
            if ~isempty(v),V(j,6)=10*log10(max(max(v),floorP)/pk);end
            if known,V(j,7)=r(b)-tr;V(j,8)=f(a)-tf;end
            V(j,9)=r(b); V(j,10)=f(a);
        end
        rows=table(repmat(c.methods(m),nt,1),(1:nt).',truth(:,1),truth(:,2), ...
            V(:,9),V(:,10),V(:,1),V(:,2),V(:,3),V(:,4),V(:,5),V(:,6),V(:,7),V(:,8), ...
            repmat(known,nt,1),'VariableNames',{'Method','Target','ReferenceRange_m', ...
            'ReferenceDoppler_Hz','PeakRange_m','PeakDoppler_Hz','PNFR_dB', ...
            'DopplerPSLR_dB','DopplerISLR_dB','RangePSLR_dB','RangeISLR_dB', ...
            'Ghost_dB','RangeError_m','DopplerError_Hz','KnownTruth'});
        T=appendComparisonTable(T,rows);
        avg=mean(V(:,1:6),1,'omitnan');
        it=c.cleanBudgets(m); counts=c.cleanCounts{m}; if isempty(counts),counts=0;end
        q=strcmp(c.metrics.Method,c.methods{m});
        row=table(c.methods(m),nt,nnz(isfinite(V(:,9))),nnz(isfinite(V(:,6))), ...       % Count nonzero or eligible entries.
            avg(1),avg(2),avg(3),avg(4),avg(5),avg(6), ...
            min(V(:,2),[],'omitnan'),max(V(:,6),[],'omitnan'), ...
            sqrt(mean(V(:,7).^2,'omitnan')),sqrt(mean(V(:,8).^2,'omitnan')), ...
            1000*c.metrics.EstimatorTime_s(q),it,sum(counts),max(counts),known, ...
            'VariableNames',{'Method','Targets','Evaluated','GhostTargets','PNFR_dB', ...
            'DopplerPSLR_dB','DopplerISLR_dB','RangePSLR_dB','RangeISLR_dB','Ghost_dB', ...
            'WorstDopplerPSLR_dB','WorstGhost_dB','RangeRMSE_m','DopplerRMSE_Hz', ...
            'Time_ms','MaxIterationsPerRange','TotalAcceptedFits','MaxAcceptedFitsPerRange','KnownTruth'});
        S=appendComparisonTable(S,row);
    end
end

% Compute peak and integrated sidelobe ratios from valid cut samples.
% The per-target evaluator supplies fixed mainlobe bounds and a peak reference.
function [pslr,islr]=paperCut(p,x,center,halfwidth,pk)
    p=p(:); x=x(:); main=abs(x-center)<=halfwidth & isfinite(p);     % Select entries that are neither NaN nor infinite.
    side=abs(x-center)>halfwidth & isfinite(p);                      % Select entries that are neither NaN nor infinite.
    pslr=NaN; islr=NaN;
    if ~any(main)||~any(side),return;end                             % Return early when the result is already determined.
    tiny=max(pk*1e-30,realmin);
    pslr=10*log10(pk/max(max(p(side)),tiny));                        % Convert a power ratio to decibels.
    islr=10*log10(max(sum(p(side)),tiny)/max(sum(p(main)),tiny));    % Convert a power ratio to decibels.
end
