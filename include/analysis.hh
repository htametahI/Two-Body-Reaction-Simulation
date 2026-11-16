#ifndef ANALYSIS_HH
#define ANALYSIS_HH

namespace Analysis {
  struct ParticleColumns { int energy, theta, phi; };
  struct ReactionColumns {
    int id, eventID;
    ParticleColumns recoil, triton;
    int hasRecoilExit, hasTritonExit, enabledRingCount, passesS3Selection;
  };
  struct SourceColumns {
    int id, eventID, z, a, ex, time, nSec;
  };
  struct GammaColumns {
    int id, eventID, energy, theta, phi, parentZ, parentA, parentEx, time;
  };
  struct S3Columns {
    int id, eventID, ringIndex, depositedEnergy, smearedKineticEnergy;
    int kineticEnergy, theta, phi;
  };
  struct TigColumns {
    int id, eventID, detNum, cryNum;
    int depositedEnergy, time;
    int theta, phi, thetaHit, phiHit;
  };
  struct BgoColumns {
    int id, eventID, detNum;
    int depositedEnergy, time;
  };
  struct Schema {
    int recoilExit, tritonExit, recoilTruth, tritonTruth;
    int s3Energy, s3EnergyByRing, s3TotalDeposit;
    ReactionColumns reaction;
    SourceColumns source;
    GammaColumns gamma;
    S3Columns s3;
    TigColumns tig;
    BgoColumns bgo;
  };
  const Schema &Get();
  void Book();
}
#endif
