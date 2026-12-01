% Fit and subtract measured-reference Doppler atoms at each range.
% The FFT map initializes the search; the final residual and restored components form the CLEAN map.
function [A,counts]=cmpWaveformClean(d,response,o)
    C=d.grid; nr=size(C,3); f=d.dopplerHz(:); t=d.tSlot(:);          % Copy the complex correlation grid and its Doppler coordinates.
    T=reshape(t,14,40).'; w=reshape(d.w,14,40).';                    % Recover the physical slot-by-symbol timestamp and weight grids.
    active=reshape(d.symbolActiveMask,14,40).';                      % Convert chronological eligibility flags to the native grid.
    response=permute(reshape(response,14,40,nr),[2 1 3]);            % Reshape and reorder axes to match the required grid.
    scale=max(max(abs(response),[],1),[],2); scale(scale<=eps)=1;    % Find a safe magnitude scale separately for each range.
    response=response./scale;                                        % Normalize each range response; the fit absorbs its amplitude scale.
    restored=complex(zeros(numel(f),nr)); counts=zeros(1,nr);        % Initialize the restored map and per-range accepted-fit counters.
    sigma=o.cleanFwhmHz/(2*sqrt(2*log(2)));                          % Convert the restoration FWHM to Gaussian standard deviation.
    score=d.RangeDopplerTapered;                                     % Initialize peak search with the tapered FFT map.

    % Iteratively locate and fit one candidate per range bin.
    % Subtract accepted atoms from the observation grid, restore their peaks and recompute the residual spectrum.
    for iter=1:o.cleanIterations                                     % Iterate over each CLEAN iteration.
        [p,idx]=max(abs(score),[],1);                                % Select the strongest residual Doppler bin independently at each range.
        tone=exp(1j*2*pi*T.*reshape(f(idx),1,1,nr));                 % Create the unit sinusoid at each selected Doppler and true timestamp.
        atom=response.*tone;                                         % Multiply the measured diagonal response by the candidate tone.
        if o.removeStaticClutter
            atom=atom-active.*(sum(sum(atom.*active,1),2)/nnz(active));                  % Remove the active mean from the model if clutter removal is enabled.
        end
        atom=atom.*active;                                           % Ensure inactive time positions contribute nothing to the fit.
        den=reshape(sum(sum(w.*abs(atom).^2,1),2),1,nr);             % Sum the weighted atom energy for each range-bin fit.
        valid=p./max(median(abs(score),1),eps)>=o.cleanMinRatio & den>eps;               % Accept only a sufficient peak-to-median ratio and nonzero atom energy.
        alpha=o.cleanGain*reshape(sum(sum(conj(atom).*(w.*C),1),2),1,nr)./max(den,eps);  % Fit the complex amplitude by weighted LS and apply the CLEAN gain.
        alpha(~valid)=0; counts=counts+valid;                        % Reject weak fits and count accepted iterations.
        C=C-atom.*reshape(alpha,1,1,nr);                             % Subtract the fitted atom independently at every range.
        peakContribution=alpha.*reshape(sum(sum(conj(tone).*(w.*atom),1),2),1,nr);       % Coherent contribution of the accepted fitted component.
        restored=restored+exp(-0.5*((f-f(idx).')/sigma).^2).*peakContribution;           % Add the accepted peak using a non-wrapping Gaussian restoration beam.
        if ~any(valid),break;end                                     % Stop CLEAN if no range bin accepts a candidate.
        score=radarColumnFFT(w.*C,t,f);                              % Transform the updated weighted residual for the next search.
    end
    A=score+restored;                                                % Combine the final residual with restored components.
end
