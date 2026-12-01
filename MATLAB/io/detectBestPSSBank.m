% Search all three PSS identities and frequency hypotheses.
% Successful acquisition initializes the tracking state and the first CPI anchor.
function [loc,bestID,bestFreqIndex,bestMetric,bestRatio,found]= ...
    detectBestPSSBank(x,bank,minMetric,minRatio)
    bestMetric=-inf;bestID=0;bestFreqIndex=1;loc=1;bestRatio=0;      % Initialize the best-match search before scanning cell identities.
    for id=0:2
        [p,f,m,r,ok]=detectPSSBankForID( ...
            x,bank(id+1,:),minMetric,minRatio);
        if ok && m>bestMetric
            loc=p;bestID=id;bestFreqIndex=f;bestMetric=m;bestRatio=r;                    % Retain the sample position, identity and scores of the stronger valid match.
        end
    end
    found=isfinite(bestMetric) && bestMetric>=minMetric;             % Accept acquisition only when a valid candidate meets the metric gate.
    if ~found,bestMetric=0;end
end
