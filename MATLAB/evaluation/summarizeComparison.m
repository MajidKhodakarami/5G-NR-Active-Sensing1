% Aggregate estimator and optional detection statistics.
% The reporting stage exports these summaries beside the individual CPI records.
function T=summarizeComparison(M,Q)
    if isempty(M),T=table();return;end                               % Return early when the result is already determined.
    ids=unique(M.Method,'stable'); n=numel(ids);v=nan(n,8);          % Initialize unavailable values as NaN.
    for k=1:n
        ix=strcmp(M.Method,ids{k});v(k,1)=nnz(ix);                   % Count nonzero or eligible entries.
        v(k,2)=mean(M.PNFR_dB(ix),'omitnan');v(k,3)=mean(M.DopplerPSLR_dB(ix),'omitnan');
        v(k,4)=mean(M.EstimatorTime_s(ix),'omitnan');
        v(k,5)=mean(M.EmpiricalNoiseROICellPfa(ix),'omitnan');
        if ~isempty(Q)
            q=strcmp(Q.Method,ids{k}) & Q.CFARAvailable;
            if any(q)
                v(k,6)=mean(double(Q.Detected(q)));
                v(k,7)=sqrt(mean(Q.RangeError_m(q).^2,'omitnan'));
                v(k,8)=sqrt(mean(Q.VelocityError_mps(q).^2,'omitnan'));
            end
        end
    end
    T=table(ids,v(:,1),v(:,2),v(:,3),v(:,4),v(:,5),v(:,6),v(:,7),v(:,8), ...
        'VariableNames',{'Method','CPIs','MeanPNFR_dB','MeanDopplerPSLR_dB','MeanEstimatorTime_s', ...
        'MeanNoiseROICellPfa','DetectionFraction','DetectedRangeRMSE_m','DetectedVelocityRMSE_mps'});
end
