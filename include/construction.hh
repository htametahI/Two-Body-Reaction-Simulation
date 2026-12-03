#ifndef CONSTRUCTION_HH
#define CONSTRUCTION_HH

#include "G4SystemOfUnits.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VPhysicalVolume.hh"
#include "G4LogicalVolume.hh"
#include "G4Box.hh"
#include "G4Tubs.hh"
#include "G4Sphere.hh"
#include "G4SubtractionSolid.hh"
#include "G4PVPlacement.hh"
#include "G4ThreeVector.hh"
#include <vector>

class DetectionSystemGriffin;

class DetectorConstruction : public G4VUserDetectorConstruction
{
  public:
    DetectorConstruction();
    ~DetectorConstruction() override = default;
    G4VPhysicalVolume* Construct() override;

    G4double GetSiDeadLayerThickness() const { return fSiDeadLayerThickness; }
    G4double GetLiFThickness() const { return fLiFThickness; }
    G4double GetCThickness() const { return fCThickness; }
    G4double GetTargetRadius() const { return fTargetRadius; }
    G4double GetTargetZOffset() const { return fTargetZOffset; }
    G4double GetLiFFrontZ() const { return fTargetZOffset; }
    G4double GetSourceHolderThickness() const { return fSourceHolderThickness; }
    G4double GetSourceHolderRadius() const { return fSourceHolderRadius; }
    G4double GetSourceHolderZOffset() const { return fSourceHolderZOffset; }
    G4ThreeVector GetSourceHolderCenter() const { return G4ThreeVector(0., 0., fSourceHolderZOffset); }

    G4int GetS3RingCount() const { return fS3RingCount; }
    G4double GetS3InnerRadius() const { return fS3InnerRadius; }
    G4double GetS3OuterRadius() const { return fS3OuterRadius; }
    G4double GetS3Thickness() const { return fS3Thickness; }
    G4double GetS3DistanceFromTargetCenter() const {
      return fS3DistanceFromTargetCenter;
    }

    G4int GetTigStart() const { return fTigStart; }
    void ComputeTigCrystalCenters();

    void AddDetectionSystemGriffinBack(G4int ndet, G4int start = 1);
	  void AddDetectionSystemGriffinBackDetector(G4int ndet);

  private: 
	  void DefineSuppressedParameters();
	  void DefineMaterials();

    G4LogicalVolume* fLogicWorld = nullptr;    //pointer to the logical World

    std::vector<G4LogicalVolume*> fS3RingLogicals;  

    G4double fSiDeadLayerThickness = 0.0;
    G4double fLiFThickness = 0.0;
    G4double fCThickness = 0.0;
    G4double fTargetRadius = 0.0;
    G4double fTargetZOffset = 0.0;
    G4double fSourceHolderThickness = 0.0;
    G4double fSourceHolderRadius = 0.0;
    G4double fSourceHolderZOffset = 0.0;

    G4double fFaradayCupZOffset = +0.0 * mm;
    G4double fFaradayCupAngle = 45.0 * deg; // right-handed about +z, from drawing IEM0241C-Rev.A
    G4double fFaradayCupPivotY = -76.2 * mm; // from drawing IEM0220B-Rev.A

    G4int fS3RingCount = 0;
    G4double fS3InnerRadius = 0.0;
    G4double fS3OuterRadius = 0.0;
    G4double fS3Thickness = 0.0;
    G4double fS3DistanceFromTargetCenter = 0.0;

    G4int fAppTig = 1;

    G4bool fUseTigressPositions = true;

    G4double fGriffinFwdBackPosition; 
    G4double fDetectorRadialDistance;

    G4int fGriffinDetectorsMapIndex;
	  G4int fGriffinDetectorsMap[16];
    G4double fGriffinDeadLayer[16][4];

    G4int fTigStart = 1;
    G4int fTigDetCount = 0;
    std::vector<G4LogicalVolume*> fTigCrystalLogicals;
    std::vector< std::pair<G4LogicalVolume*, G4int> > fTigBGOLogicals;
    std::vector<G4ThreeVector> fTigCrystalCenters; // same index as fTigCrystalLogicals

    G4int fDetectorShieldSelect;
    G4int fHevimetSelector;

	  //booleans which control which histograms are created (these are set by the detector construction)
	  G4bool fGriffin;

    virtual void ConstructSDandField() override; 
    
    
};

#endif
