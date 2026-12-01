% Estimate local training-cell noise and apply CA-CFAR.
% The comparison module uses the detection and validity masks for optional truth metrics.
function [det,valid]=cmpCACFAR(p,guard,training,pfa,minFraction)
    assert(numel(guard)==2 && numel(training)==2 && all(guard>=0) && all(training>=1) ...                    % Reject incompatible inputs or dimensions.
        && all(guard==floor(guard)) && all(training==floor(training)) && pfa>0 && pfa<1);
    assert(minFraction>0 && minFraction<=1);                         % Reject incompatible inputs or dimensions.
    guard=guard(:).';training=training(:).';half=guard+training;     % Use row vectors for guard/training extents and their combined half-width.
    finite=isfinite(p);x=p;x(~finite)=0;                             % Mask nonfinite power cells and zero them before summation.

    % Compute local training counts and power sums.
    % Subtract the guard rectangle so the cell under test is excluded from its own noise estimate.
    boxsum=@(z,h) conv2(conv2(z,ones(2*h(1)+1,1),'same'),ones(1,2*h(2)+1),'same');       % Define a separable rectangular sum using two convolutions.
    n=boxsum(double(finite),half)-boxsum(double(finite),guard);      % Count finite training cells by subtracting the guard rectangle.
    total=max(0,boxsum(x,half)-boxsum(x,guard));                     % Sum training-cell power, excluding the guard region and test cell.
    nominalCount=prod(2*half+1)-prod(2*guard+1);                     % Compute the full interior training-cell count.
    valid=finite & n>=ceil(minFraction*nominalCount);                % Reject cells lacking the required number of finite training samples.
    alpha=n.*expm1(-log(pfa)./max(n,1));                             % Calculate the CA-CFAR factor using the actual local training count.
    threshold=alpha.*total./max(n,1);                                % Multiply local average training power by the threshold factor.
    det=valid & p>threshold & p>0;                                   % Mark valid positive-power cells exceeding their local threshold.
end
